"""Audio input validation and the fixed-length framing shared by several models."""

import math
import os

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from loguru import logger

# Bounds on the audio Jabberjay will process. Both come straight from the
# file header or the caller, and every model resamples the whole clip, so
# without them a few-KB file can claim a 1 Hz rate (upsampled thousands of
# times) or an hour of audio and exhaust memory in a service that scores
# uploads. The range covers every real recording rate, from 8 kHz telephony
# up to 384 kHz studio audio.
MIN_SAMPLE_RATE = 4_000
MAX_SAMPLE_RATE = 384_000
MAX_DURATION_SECONDS = 600

# HuBERT, Wav2Vec2 and WavLM read the whole clip in one pass, and their
# memory grows with its length: HuBERT on CPU peaks at about 3 GB for 60s
# and 5.6 GB for 5 minutes (Wav2Vec2, a larger model, needs more). Those
# models take at most this much audio.
MAX_WHOLE_CLIP_SECONDS = 60

# Samples (frames x channels) read_audio_file() decodes per block: memory
# stays bounded by this however many channels a file declares.
_READ_BLOCK_SAMPLES = 1 << 20

# torchaudio's polyphase resampler builds a kernel of about
# (target / g) x (source / g) taps, where g = gcd(source, target). Standard
# rates share large factors (44.1 kHz -> 16 kHz is 441 x 160), but a rate
# such as 44101 Hz shares none and would need ~2.8 GB; above this many taps
# resample() switches to soxr, whose cost doesn't depend on the ratio.
_MAX_SINC_KERNEL_TAPS = 1_000_000


def check_sample_rate(sr: object) -> float:
    """Return ``sr`` as a float; raise ``ValueError`` unless it is a whole
    number of Hz between ``MIN_SAMPLE_RATE`` and ``MAX_SAMPLE_RATE``."""
    if isinstance(sr, bool) or not isinstance(sr, (int, float, np.number)):
        raise ValueError(f"Sample rate must be a number, got {type(sr).__name__}.")
    if not math.isfinite(float(sr)) or sr <= 0:
        raise ValueError(f"Invalid sample rate: {sr}. Must be a positive number.")
    if not float(sr).is_integer():
        raise ValueError(f"Invalid sample rate: {sr}. Must be a whole number of Hz.")
    if not MIN_SAMPLE_RATE <= sr <= MAX_SAMPLE_RATE:
        raise ValueError(
            f"Unsupported sample rate: {sr} Hz. Must be between "
            f"{MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz."
        )
    return float(sr)


def check_duration(
    n_samples: int, sr: float, max_seconds: float | None = None, who: str = "Jabberjay"
) -> None:
    """Raise ``ValueError`` if ``n_samples`` at ``sr`` is over ``max_seconds``.

    ``max_seconds`` defaults to ``MAX_DURATION_SECONDS``; ``who`` names what
    imposes the limit in the message.
    """
    limit = MAX_DURATION_SECONDS if max_seconds is None else max_seconds
    if n_samples > limit * sr:
        raise ValueError(
            f"Audio is longer than {limit}s, the most {who} accepts. "
            "Trim or split the clip first."
        )


def _header_frames(f: sf.SoundFile) -> int:
    """The frame count the file's header claims; may be absent or wrong."""
    return f.frames


def read_audio_file(
    path: str | os.PathLike, max_seconds: float | None = None, who: str = "Jabberjay"
) -> tuple[np.ndarray, int]:
    """Decode an audio file as mono float32 at its native rate, within bounds.

    The header's sample rate is checked before anything is decoded. The file
    is then read in blocks of at most ``_READ_BLOCK_SAMPLES`` samples, each
    averaged to mono straight into one output buffer, counting only the
    frames each read actually returns, and reading stops one frame past the
    duration limit. Memory is therefore bounded by the limit
    alone, whatever the header claims for the rate, length or channel count.

    ``max_seconds`` (default ``MAX_DURATION_SECONDS``) and ``who`` are as for
    ``check_duration``; ``detect()`` passes a model's own, lower limit.

    Raises:
        ValueError: If the sample rate is unsupported or the audio is longer
            than the limit.
        soundfile.LibsndfileError: If the file can't be decoded.
    """
    limit = MAX_DURATION_SECONDS if max_seconds is None else max_seconds
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        check_sample_rate(sr)
        cap = int(limit * sr) + 1  # one frame past the limit proves it's too long
        blocksize = max(1, _READ_BLOCK_SAMPLES // f.channels)
        # Size the buffer from the header's frame count, but never trust it:
        # the cap bounds it, and it grows if the header understates the length
        claimed = _header_frames(f)
        out = np.empty(min(claimed, cap) if claimed > 0 else blocksize, np.float32)
        # read() returns only the frames it decoded, which can be fewer than
        # asked for; blocks() would yield the full block regardless, padding
        # it with stale data. Count what each read returns; zero means EOF.
        buffer = np.empty((blocksize, f.channels), np.float32)
        n = 0
        while True:
            want = min(blocksize, cap - n)
            block = f.read(want, dtype="float32", always_2d=True, out=buffer[:want])
            m = block.shape[0]
            if m == 0:
                break
            check_duration(n + m, sr, limit, who)
            if n + m > out.shape[0]:
                grown = np.empty(min(max(2 * out.shape[0], n + m), cap), np.float32)
                grown[:n] = out[:n]
                out = grown
            if f.channels > 1:
                np.mean(block, axis=1, out=out[n : n + m])
            else:
                out[n : n + m] = block[:, 0]
            n += m
    # If the header overstated the length, return a view of the decoded part
    # rather than a trimmed copy, which would briefly hold two waveforms near
    # the cap. The unused tail is bounded by the same cap as any valid file.
    return out[:n], sr


def prepare_audio(
    y: object, sr: object, max_seconds: float | None = None, who: str = "Jabberjay"
) -> tuple[np.ndarray, float]:
    """Validate pre-loaded audio and normalise it to mono float32 samples.

    Every model assumes a 1-D floating-point waveform; without this check a
    stereo, integer or NaN-filled array either crashes deep inside torch or
    librosa with an unrelated message, or — worse — runs and returns a
    confident but meaningless score.

    Accepts any array-like ``y``. Integer PCM (e.g. ``int16`` straight from
    ``soundfile``/``scipy.io.wavfile``) is scaled to [-1, 1]. Two-dimensional
    input is treated as multi-channel and averaged to mono, in either
    ``(channels, samples)`` (librosa) or ``(samples, channels)`` (soundfile)
    layout — whichever axis is shorter is taken as the channel axis.

    Raises:
        ValueError: If the audio is empty, non-numeric, has more than two
            dimensions, contains NaN/inf, is longer than ``max_seconds``
            (default ``MAX_DURATION_SECONDS``), or ``sr`` isn't a whole
            number of Hz between ``MIN_SAMPLE_RATE`` and ``MAX_SAMPLE_RATE``.
    """
    rate = check_sample_rate(sr)

    samples = np.asarray(y)
    if samples.dtype == np.bool_ or not np.issubdtype(samples.dtype, np.number):
        raise ValueError(f"Audio must be numeric samples, got dtype {samples.dtype}.")
    if np.issubdtype(samples.dtype, np.complexfloating):
        raise ValueError("Audio must be real-valued, got complex samples.")

    if samples.size == 0:
        raise ValueError("Audio array is empty — nothing to classify.")
    if samples.ndim not in (1, 2):
        raise ValueError(
            "Audio must be a 1-D (mono) or 2-D (multi-channel) array, "
            f"got shape {samples.shape}."
        )
    # Check the length from the shape, before the float64 copy and downmix
    # below allocate anything; in 2-D input the longer axis is time
    check_duration(max(samples.shape), rate, max_seconds, who)

    # Scale integer PCM before any downmix: mean() would silently promote it
    # to float64 and skip this
    if np.issubdtype(samples.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(samples.dtype).max + 1) / 2
        samples = (samples.astype(np.float64) - midpoint) / midpoint
    elif np.issubdtype(samples.dtype, np.integer):
        samples = samples.astype(np.float64) / -np.iinfo(samples.dtype).min

    if samples.ndim == 2:
        channel_axis = 0 if samples.shape[0] <= samples.shape[1] else 1
        logger.debug(f"Downmixing {samples.shape[channel_axis]} channels to mono")
        samples = samples.mean(axis=channel_axis)

    samples = np.ascontiguousarray(samples, dtype=np.float32)
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    if not samples.any():
        logger.warning("Audio is pure silence; any prediction will be meaningless")
    return samples, rate


def resample(y: np.ndarray, sr: float, target_sr: int) -> torch.Tensor:
    """Return ``y`` as a float tensor at ``target_sr``.

    Uses torchaudio's sinc resampler, the one the models were evaluated
    with, unless the two rates share so few factors that its kernel would
    be huge (see ``_MAX_SINC_KERNEL_TAPS``); those fall back to soxr.
    """
    audio = torch.from_numpy(y).float()
    if sr == target_sr:
        return audio
    source_sr = int(sr)
    g = math.gcd(source_sr, target_sr)
    if (source_sr // g) * (target_sr // g) <= _MAX_SINC_KERNEL_TAPS:
        return torchaudio.functional.resample(audio, source_sr, target_sr)
    logger.debug(f"Resampling {source_sr}Hz -> {target_sr}Hz with soxr")
    out = librosa.resample(
        audio.numpy(), orig_sr=source_sr, target_sr=target_sr, res_type="soxr_hq"
    )
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


def fixed_length(audio: torch.Tensor, length: int) -> torch.Tensor:
    """Trim ``audio`` to ``length`` samples, or loop it until it fills them.

    The fixed-input anti-spoofing models (RawNet2, Spectra, DF Arena) were
    trained on exactly ``length`` samples framed this way, so only the first
    ``length`` samples of a longer clip are scored.
    """
    n = audio.shape[0]
    if n == 0:
        raise ValueError(
            "Input audio array is empty; cannot run inference on zero samples."
        )
    if n >= length:
        return audio[:length]
    return audio.repeat(length // n + 1)[:length]

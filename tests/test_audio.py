"""Unit tests for audio input validation and fixed-length framing."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from Jabberjay.Utilities import audio
from Jabberjay.Utilities.audio import (
    fixed_length,
    prepare_audio,
    read_audio_file,
    resample,
)


class TestPrepareAudio:
    def test_float_mono_passes_through_as_float32(self):
        y, sr = prepare_audio(np.array([0.1, -0.2], dtype=np.float64), 16000)
        assert y.dtype == np.float32
        np.testing.assert_allclose(y, [0.1, -0.2], rtol=1e-6)
        assert sr == 16000.0
        assert isinstance(sr, float)

    def test_accepts_python_lists(self):
        y, _ = prepare_audio([0.0, 0.5], 8000)
        assert isinstance(y, np.ndarray)

    def test_accepts_numpy_scalar_sample_rate(self):
        _, sr = prepare_audio(np.ones(4), np.int64(22050))
        assert sr == 22050.0

    @pytest.mark.parametrize(
        ("dtype", "raw", "expected"),
        [
            (np.int16, [0, 16384, -32768], [0.0, 0.5, -1.0]),
            (np.int32, [0, 2**30, -(2**31)], [0.0, 0.5, -1.0]),
            (np.int8, [0, 64, -128], [0.0, 0.5, -1.0]),
            (np.uint8, [128, 192, 0], [0.0, 0.5, -1.0]),
        ],
    )
    def test_integer_pcm_is_scaled_to_unit_range(self, dtype, raw, expected):
        y, _ = prepare_audio(np.array(raw, dtype=dtype), 16000)
        np.testing.assert_allclose(y, expected)

    def test_channels_first_is_downmixed(self):
        stereo = np.stack([np.full(100, 0.2), np.full(100, 0.4)])  # (2, 100)
        y, _ = prepare_audio(stereo, 16000)
        assert y.shape == (100,)
        np.testing.assert_allclose(y, 0.3)

    def test_integer_stereo_is_scaled_then_downmixed(self):
        stereo = np.array([[16384, 16384, 16384], [0, 0, 0]], dtype=np.int16)
        y, _ = prepare_audio(stereo, 16000)
        np.testing.assert_allclose(y, 0.25)

    def test_channels_last_is_downmixed(self):
        stereo = np.stack([np.full(100, 0.2), np.full(100, 0.4)], axis=1)  # (100, 2)
        y, _ = prepare_audio(stereo, 16000)
        assert y.shape == (100,)
        np.testing.assert_allclose(y, 0.3)

    @pytest.mark.parametrize("sr", [0, -1, float("nan"), float("inf")])
    def test_invalid_sample_rate_rejected(self, sr):
        with pytest.raises(ValueError, match="sample rate"):
            prepare_audio(np.ones(4), sr)

    @pytest.mark.parametrize("sr", [16000.5, 44100.1])
    def test_fractional_sample_rate_rejected(self, sr):
        # models resample with int(sr); a fractional rate would be truncated
        with pytest.raises(ValueError, match="whole number"):
            prepare_audio(np.ones(4), sr)

    @pytest.mark.parametrize("sr", [1, 3999, 384001, 4_000_000_000])
    def test_out_of_range_sample_rate_rejected(self, sr):
        # a header claiming 1 Hz would be upsampled thousands of times
        with pytest.raises(ValueError, match="Unsupported sample rate"):
            prepare_audio(np.ones(4), sr)

    @pytest.mark.parametrize("sr", [4000, 384000, 44100.0])
    def test_sample_rate_range_bounds_accepted(self, sr):
        _, out_sr = prepare_audio(np.ones(4), sr)
        assert out_sr == float(sr)

    def test_audio_longer_than_cap_rejected(self, monkeypatch):
        monkeypatch.setattr(audio, "MAX_DURATION_SECONDS", 2)
        with pytest.raises(ValueError, match="longer than 2s"):
            prepare_audio(np.ones(8001), 4000)

    def test_length_checked_before_conversion_and_downmix(self, monkeypatch):
        # an over-long clip must be refused before the float64 copy of its
        # integer PCM and the downmix allocate anything (8x its int16 size)
        import tracemalloc

        monkeypatch.setattr(audio, "MAX_DURATION_SECONDS", 2)
        too_long = np.zeros((2, 500_000), dtype=np.int16)  # 2 MB, 125s at 4 kHz
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="longer than 2s"):
                prepare_audio(too_long, 4000)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < too_long.nbytes

    def test_audio_at_cap_accepted(self, monkeypatch):
        monkeypatch.setattr(audio, "MAX_DURATION_SECONDS", 2)
        y, _ = prepare_audio(np.ones((2, 8000)), 4000)
        assert y.shape == (8000,)

    @pytest.mark.parametrize("sr", ["16000", None, True])
    def test_non_numeric_sample_rate_rejected(self, sr):
        with pytest.raises(ValueError, match="Sample rate must be a number"):
            prepare_audio(np.ones(4), sr)

    def test_empty_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            prepare_audio(np.array([], dtype=np.float32), 16000)

    def test_empty_multichannel_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            prepare_audio(np.zeros((2, 0)), 16000)

    def test_three_dimensional_rejected(self):
        with pytest.raises(ValueError, match=r"1-D .* or 2-D"):
            prepare_audio(np.zeros((2, 2, 2)), 16000)

    def test_scalar_rejected(self):
        with pytest.raises(ValueError, match=r"1-D .* or 2-D"):
            prepare_audio(np.float32(0.5), 16000)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_rejected(self, bad):
        with pytest.raises(ValueError, match="NaN or infinite"):
            prepare_audio(np.array([0.0, bad]), 16000)

    def test_boolean_rejected(self):
        with pytest.raises(ValueError, match="numeric"):
            prepare_audio(np.array([True, False]), 16000)

    def test_strings_rejected(self):
        with pytest.raises(ValueError, match="numeric"):
            prepare_audio(np.array(["a", "b"]), 16000)

    def test_complex_rejected(self):
        with pytest.raises(ValueError, match="real-valued"):
            prepare_audio(np.array([1 + 1j, 0j]), 16000)

    def test_silence_is_accepted_with_a_warning(self):
        from loguru import logger

        messages: list[str] = []
        logger.enable("Jabberjay")
        handler = logger.add(messages.append, level="WARNING")
        try:
            y, _ = prepare_audio(np.zeros(100), 16000)
        finally:
            logger.remove(handler)
            logger.disable("Jabberjay")
        assert not y.any()
        assert any("silence" in m for m in messages)


class TestReadAudioFile:
    def _write(self, tmp_path, data, sr, name="clip.wav"):
        import soundfile as sf

        path = tmp_path / name
        sf.write(path, data, sr)
        return path

    def test_mono_matches_librosa(self, tmp_path):
        import librosa

        data = np.random.default_rng(0).uniform(-0.5, 0.5, 4000).astype(np.float32)
        path = self._write(tmp_path, data, 8000)
        y, sr = read_audio_file(path)
        expected, expected_sr = librosa.load(path, sr=None)
        assert sr == expected_sr == 8000
        assert y.dtype == np.float32
        np.testing.assert_array_equal(y, expected)

    def test_multichannel_is_averaged_to_mono(self, tmp_path):
        import librosa

        rng = np.random.default_rng(1)
        data = rng.uniform(-0.5, 0.5, (4000, 3)).astype(np.float32)
        path = self._write(tmp_path, data, 8000)
        y, _ = read_audio_file(path)
        expected, _ = librosa.load(path, sr=None, mono=True)
        np.testing.assert_allclose(y, expected, atol=1e-6)

    def test_block_reads_match_a_single_read(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(2)
        path = self._write(tmp_path, rng.uniform(-0.5, 0.5, (5000, 2)), 8000)
        whole, _ = read_audio_file(path)
        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 64)
        blocked, _ = read_audio_file(path)
        np.testing.assert_array_equal(blocked, whole)

    def test_block_size_scales_with_channel_count(self, tmp_path, monkeypatch):
        # the budget is in samples, so a file declaring many channels gets
        # proportionally fewer frames per block
        import soundfile as sf

        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 600)
        path = self._write(tmp_path, np.zeros((1000, 6)), 8000)
        original = sf.SoundFile.read
        with patch.object(
            sf.SoundFile, "read", autospec=True, side_effect=original
        ) as spy:
            read_audio_file(path)
        assert spy.call_args_list[0].args[1] == 100  # frames requested per read

    def test_more_channels_than_the_block_budget(self, tmp_path, monkeypatch):
        # each block holds at least one frame, however many channels
        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 2)
        path = self._write(tmp_path, np.full((10, 6), 0.25), 8000)
        y, _ = read_audio_file(path)
        np.testing.assert_allclose(y, np.full(10, 0.25), atol=1e-4)

    def test_rate_checked_before_decoding(self, tmp_path):
        import soundfile as sf

        path = self._write(tmp_path, np.zeros(100), 1)
        with (
            patch.object(sf.SoundFile, "read") as mock_read,
            pytest.raises(ValueError, match="Unsupported sample rate"),
        ):
            read_audio_file(path)
        mock_read.assert_not_called()

    def test_stops_decoding_once_past_the_cap(self, tmp_path, monkeypatch):
        import soundfile as sf

        monkeypatch.setattr(audio, "MAX_DURATION_SECONDS", 1)
        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 1000)
        path = self._write(tmp_path, np.zeros(4000 * 5), 4000)
        read = []
        original = sf.SoundFile.read

        def spy(self, *args, **kwargs):
            block = original(self, *args, **kwargs)
            read.append(len(block))
            return block

        with (
            patch.object(sf.SoundFile, "read", spy),
            pytest.raises(ValueError, match="longer than 1s"),
        ):
            read_audio_file(path)
        assert sum(read) == 4001  # one frame past the 4000-frame cap, not 20000

    def test_short_reads_count_only_decoded_frames(self, tmp_path, monkeypatch):
        # a decoder may return fewer frames than asked for; only those are
        # audio, and reading continues until a read returns none
        import soundfile as sf

        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 1000)
        data = np.random.default_rng(4).uniform(-0.5, 0.5, (5000, 2))
        path = self._write(tmp_path, data, 8000)
        expected, _ = read_audio_file(path)
        original = sf.SoundFile.read

        def short_read(self, frames=-1, *args, out=None, **kwargs):
            if out is not None:
                out = out[:7]  # the decoder delivers 7 frames per call
            return original(self, min(frames, 7), *args, out=out, **kwargs)

        with patch.object(sf.SoundFile, "read", short_read):
            y, _ = read_audio_file(path)
        np.testing.assert_array_equal(y, expected)

    def test_peak_memory_is_one_output_buffer(self, tmp_path, monkeypatch):
        # blocks are averaged straight into the output; keeping them and
        # concatenating would hold two full copies at once
        import tracemalloc

        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 20_000)
        path = self._write(tmp_path, np.zeros((400_000, 2)), 8000)
        tracemalloc.start()
        try:
            y, _ = read_audio_file(path)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert y.shape == (400_000,)
        assert peak < 1.5 * y.nbytes

    def test_peak_memory_when_header_slightly_overstates(self, tmp_path, monkeypatch):
        # the buffer is sized from the header; trimming the few missing frames
        # must shrink it in place, not copy the whole waveform
        import tracemalloc

        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 20_000)
        monkeypatch.setattr(audio, "_header_frames", lambda f: f.frames + 50)
        path = self._write(tmp_path, np.zeros(400_000), 8000)
        tracemalloc.start()
        try:
            y, _ = read_audio_file(path)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert y.shape == (400_000,)
        assert peak < 1.5 * y.nbytes

    @pytest.mark.parametrize("claimed", [0, 10, 10**9])
    def test_header_frame_count_is_not_trusted(self, tmp_path, monkeypatch, claimed):
        # unknown, understated (buffer grows) or overstated (trimmed to fit);
        # small blocks make the buffer grow mid-read, after data is written
        monkeypatch.setattr(audio, "_READ_BLOCK_SAMPLES", 700)
        data = np.random.default_rng(3).uniform(-0.5, 0.5, 5000).astype(np.float32)
        path = self._write(tmp_path, data, 8000)
        expected, _ = read_audio_file(path)
        with patch.object(audio, "_header_frames", return_value=claimed):
            y, _ = read_audio_file(path)
        np.testing.assert_array_equal(y, expected)

    def test_lower_limit_for_a_model(self, tmp_path):
        path = self._write(tmp_path, np.zeros(4000 * 3), 4000)
        with pytest.raises(ValueError, match="longer than 2s, the most HuBERT"):
            read_audio_file(path, max_seconds=2, who="HuBERT")

    def test_empty_file_gives_empty_audio(self, tmp_path):
        path = self._write(tmp_path, np.zeros(0), 8000)
        y, sr = read_audio_file(path)
        assert y.shape == (0,)
        assert sr == 8000


class TestResample:
    def test_same_rate_is_a_float_tensor_copy(self):
        out = resample(np.ones(10, dtype=np.float64), 16000, 16000)
        assert out.dtype == torch.float32
        assert out.shape == (10,)

    def test_changes_length_by_rate_ratio(self):
        out = resample(np.ones(8000, dtype=np.float32), 8000, 16000)
        assert out.shape == (16000,)

    def test_standard_rate_uses_torchaudio(self):
        with patch("librosa.resample") as mock_soxr:
            out = resample(np.ones(4410, dtype=np.float32), 44100, 16000)
        mock_soxr.assert_not_called()
        assert out.shape == (1600,)

    def test_coprime_rate_avoids_huge_sinc_kernel(self):
        # 44101 shares no factor with 16000: torchaudio's kernel would be
        # ~16000 x 44101 taps (~2.8 GB), so soxr must be used instead
        with patch("torchaudio.functional.resample") as mock_sinc:
            out = resample(np.ones(44101, dtype=np.float32), 44101, 16000)
        mock_sinc.assert_not_called()
        assert out.dtype == torch.float32
        assert out.shape == (16000,)


class TestFixedLength:
    def test_trims_long_audio(self):
        out = fixed_length(torch.arange(10.0), 4)
        assert out.tolist() == [0.0, 1.0, 2.0, 3.0]

    def test_loops_short_audio(self):
        out = fixed_length(torch.tensor([1.0, 2.0, 3.0]), 7)
        assert out.tolist() == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0]

    def test_exact_length_unchanged(self):
        out = fixed_length(torch.ones(5), 5)
        assert out.shape == (5,)

    def test_empty_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            fixed_length(torch.zeros(0), 5)

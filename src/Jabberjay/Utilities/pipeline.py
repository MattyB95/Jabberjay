from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import torch
from loguru import logger
from transformers import Pipeline, pipeline

from Jabberjay.Utilities.audio import check_duration, resample
from Jabberjay.Utilities.device import get_device
from Jabberjay.Utilities.hugging_face import revision_for
from Jabberjay.Utilities.label_normalizer import normalize_pipeline_scores
from Jabberjay.Utilities.model_cache import cached_loader
from Jabberjay.Utilities.types import Label, PredictionScore


@cached_loader(maxsize=8)
def load_pipeline(
    task: Literal["audio-classification", "image-classification"], model_id: str
) -> Pipeline:
    """Load and cache a transformers pipeline at the model's pinned revision."""
    device = get_device()
    revision = revision_for(model_id)
    logger.info(f"Loading model: {model_id}@{revision[:7]} on {device}")
    return pipeline(
        task,
        model=model_id,
        revision=revision,
        device=torch.device(device),
    )


def run_pipeline(
    model_id: str,
    y: np.ndarray,
    sr: float,
    model_name: str,
    label_map: Mapping[str, Label] | None = None,
    max_seconds: float | None = None,
    scored_samples: Callable[[Any], int] | None = None,
) -> list[PredictionScore]:
    """Run a cached transformers audio-classification pipeline on ``y``.

    ``y`` is resampled here to the rate the pipeline's feature extractor
    expects, through ``resample()`` rather than the pipeline's own
    torchaudio call: that call has no guard for rates whose sinc kernel
    would be huge. For ordinary rates both make the same torchaudio call,
    so scores are unchanged.

    ``max_seconds`` caps the clip for models that read it whole, checked
    before the model is loaded. ``scored_samples``, given the feature
    extractor, returns how many resampled samples can affect the result;
    the rest are dropped before feature extraction.
    """
    if max_seconds is not None:
        check_duration(len(y), sr, max_seconds, who=model_name)
    pipe = load_pipeline("audio-classification", model_id)
    extractor = pipe.feature_extractor
    if extractor is None:  # every audio-classification checkpoint ships one
        raise RuntimeError(f"{model_id} has no feature extractor to resample for.")
    target_sr = int(extractor.sampling_rate)
    logger.debug(f"Running {model_name} inference on {len(y)} samples at {int(sr)}Hz")
    audio = resample(y, sr, target_sr).numpy()
    if scored_samples is not None:
        audio = audio[: scored_samples(extractor)]
    raw = pipe({"raw": audio, "sampling_rate": target_sr})
    return normalize_pipeline_scores(raw, label_map=label_map)

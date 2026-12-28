from typing import Any

import numpy as np

from Jabberjay.Utilities.enum_handler import Dataset
from Jabberjay.Utilities.pipeline import run_pipeline
from Jabberjay.Utilities.types import PredictionScore


def model_id(dataset: Dataset) -> str:
    return f"MattyB95/AST-{dataset.value}-Synthetic-Voice-Detection"


def scored_samples(extractor: Any) -> int:
    """Samples, at the extractor's rate, that can affect AST's prediction.

    AST's feature extractor computes Kaldi filterbanks (25 ms windows every
    10 ms, edges snipped, no dither) for the whole waveform, then keeps only
    the first ``max_length`` frames and normalises them by a fixed mean and
    std. Each frame depends only on its own window, so samples past the last
    kept frame can't change the result: dropping them leaves the features
    identical while bounding the extractor's memory on long clips.
    """
    hop = extractor.sampling_rate // 100  # 10 ms
    window = extractor.sampling_rate * 25 // 1000  # 25 ms
    return (extractor.max_length - 1) * hop + window


def predict(y: np.ndarray, sr: float, dataset: Dataset) -> list[PredictionScore]:
    return run_pipeline(model_id(dataset), y, sr, "AST", scored_samples=scored_samples)

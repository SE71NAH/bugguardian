from __future__ import annotations

import numpy as np

from .metrics_utils import selective_metrics


def get_probabilities(model, texts) -> np.ndarray:
    return model.predict_proba(texts)


def apply_abstention(probabilities: np.ndarray, threshold: float):
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    accepted_mask = confidence >= threshold
    decision = np.where(accepted_mask, 'AUTO', 'MANUAL_REVIEW')
    return {
        'predicted_label': predicted,
        'confidence': confidence,
        'accepted_mask': accepted_mask,
        'decision': decision,
    }


def evaluate_threshold(y_true, probabilities: np.ndarray, threshold: float):
    outputs = apply_abstention(probabilities, threshold)
    metrics = selective_metrics(y_true, outputs['predicted_label'], outputs['accepted_mask'])
    metrics['threshold'] = float(threshold)
    return metrics

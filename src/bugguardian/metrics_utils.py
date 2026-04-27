from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support


def positive_class_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average='binary',
        pos_label=1,
        zero_division=0,
    )
    return {
        'positive_precision': float(precision),
        'positive_recall': float(recall),
        'positive_f1': float(f1),
    }


def binary_metrics(y_true, y_pred, y_score=None):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average='macro',
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'predicted_positive_rate': float((np.asarray(y_pred) == 1).mean()) if len(y_pred) else 0.0,
        **positive_class_metrics(y_true, y_pred),
    }
    if y_score is not None:
        try:
            out['average_precision'] = float(average_precision_score(y_true, y_score))
        except Exception:
            out['average_precision'] = float('nan')
    else:
        out['average_precision'] = float('nan')
    return out


def selective_metrics(y_true, y_pred, accepted_mask):
    accepted_mask = np.asarray(accepted_mask, dtype=bool)
    accepted = int(accepted_mask.sum())
    total = int(len(accepted_mask))
    coverage = float(accepted / total) if total else 0.0
    review_rate = 1.0 - coverage
    if accepted == 0:
        return {
            'coverage': coverage,
            'review_rate': review_rate,
            'auto_count': 0,
            'selective_precision': 0.0,
            'selective_recall': 0.0,
            'selective_f1': 0.0,
        }
    metrics = positive_class_metrics(np.asarray(y_true)[accepted_mask], np.asarray(y_pred)[accepted_mask])
    return {
        'coverage': coverage,
        'review_rate': review_rate,
        'auto_count': accepted,
        'selective_precision': metrics['positive_precision'],
        'selective_recall': metrics['positive_recall'],
        'selective_f1': metrics['positive_f1'],
    }

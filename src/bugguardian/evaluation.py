from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .confidence import evaluate_threshold, get_probabilities
from .metrics_utils import binary_metrics


@dataclass
class ProjectRun:
    project: str
    seed: int
    train_size: int
    test_size: int


def iterate_project_splits(frame: pd.DataFrame, seeds, test_size: float):
    for project, project_frame in frame.groupby('project'):
        X = project_frame['text'].values
        y = project_frame['label'].values
        for seed in seeds:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=seed, stratify=y
            )
            yield ProjectRun(project, int(seed), len(X_train), len(X_test)), X_train, X_test, y_train, y_test


def evaluate_within_project(frame: pd.DataFrame, seeds, test_size: float, builders):
    rows = []
    for run, X_train, X_test, y_train, y_test in iterate_project_splits(frame, seeds, test_size):
        for model_name, builder in builders.items():
            model = builder()
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            probabilities = get_probabilities(model, X_test)
            positive_score = probabilities[:, 1] if probabilities.ndim == 2 and probabilities.shape[1] > 1 else None
            best_params = getattr(model, 'best_params_', {})
            rows.append({
                'project': run.project,
                'seed': run.seed,
                'model': model_name,
                'train_size': run.train_size,
                'test_size': run.test_size,
                'best_params': str(best_params),
                **binary_metrics(y_test, pred, y_score=positive_score),
            })
    return pd.DataFrame(rows)


def summarise_within_project(results: pd.DataFrame) -> pd.DataFrame:
    cols = ['precision', 'recall', 'f1', 'positive_precision', 'positive_recall', 'positive_f1', 'predicted_positive_rate', 'average_precision']
    summary = results.groupby(['project', 'model'])[cols].agg(['mean', 'std']).reset_index()
    summary.columns = ['project', 'model'] + [f'{metric}_{stat}' for metric in cols for stat in ['mean', 'std']]
    return summary


def evaluate_cross_project(frame: pd.DataFrame, builders):
    rows = []
    for held_out in sorted(frame['project'].unique()):
        train_frame = frame[frame['project'] != held_out]
        test_frame = frame[frame['project'] == held_out]
        X_train = train_frame['text'].values
        y_train = train_frame['label'].values
        X_test = test_frame['text'].values
        y_test = test_frame['label'].values
        for model_name, builder in builders.items():
            model = builder()
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            probabilities = get_probabilities(model, X_test)
            positive_score = probabilities[:, 1] if probabilities.ndim == 2 and probabilities.shape[1] > 1 else None
            rows.append({
                'held_out_project': held_out,
                'train_size': len(X_train),
                'test_size': len(X_test),
                'model': model_name,
                'best_params': str(getattr(model, 'best_params_', {})),
                **binary_metrics(y_test, pred, y_score=positive_score),
            })
    return pd.DataFrame(rows)


def evaluate_confidence_thresholds(frame: pd.DataFrame, seeds, test_size: float, thresholds, builder):
    rows = []
    for run, X_train, X_test, y_train, y_test in iterate_project_splits(frame, seeds, test_size):
        model = builder()
        model.fit(X_train, y_train)
        probabilities = get_probabilities(model, X_test)
        for threshold in thresholds:
            rows.append({'project': run.project, 'seed': run.seed, **evaluate_threshold(y_test, probabilities, threshold)})
    return pd.DataFrame(rows)


def summarise_confidence(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(['project', 'threshold'])[['coverage', 'review_rate', 'selective_precision', 'selective_recall', 'selective_f1']].agg(['mean', 'std']).reset_index()
    grouped.columns = [
        'project', 'threshold',
        'coverage_mean', 'coverage_std',
        'review_rate_mean', 'review_rate_std',
        'selective_precision_mean', 'selective_precision_std',
        'selective_recall_mean', 'selective_recall_std',
        'selective_f1_mean', 'selective_f1_std',
    ]
    return grouped

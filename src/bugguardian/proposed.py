from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .features import build_vectorizer


def build_proposed_pipeline(config: dict, class_weight='__default__', C: float | None = None) -> Pipeline:
    params = config['proposed']
    if class_weight == '__default__':
        class_weight = params['class_weight']
    if C is None:
        C = params['C']
    return Pipeline([
        ('tfidf', build_vectorizer(config)),
        ('clf', LogisticRegression(
            solver=params['solver'],
            max_iter=params['max_iter'],
            class_weight=class_weight,
            C=C,
        )),
    ])


def build_tuned_proposed_search(config: dict, class_weight='__default__'):
    params = config['proposed']
    pipeline = build_proposed_pipeline(config, class_weight=class_weight)
    cv = StratifiedKFold(n_splits=int(params.get('cv_folds', 3)), shuffle=True, random_state=0)
    return GridSearchCV(
        estimator=pipeline,
        param_grid={'clf__C': list(params.get('C_grid', [params['C']]))},
        scoring=params.get('scoring', 'f1'),
        cv=cv,
        n_jobs=1,
        refit=True,
    )

from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .features import build_vectorizer


def build_baseline_pipeline(config: dict, var_smoothing: float | None = None) -> Pipeline:
    params = config['baseline']
    if var_smoothing is None:
        var_smoothing = params['var_smoothing']
    return Pipeline([
        ('tfidf', build_vectorizer(config)),
        ('to_dense', FunctionTransformer(lambda x: x.toarray(), accept_sparse=True)),
        ('clf', GaussianNB(var_smoothing=var_smoothing)),
    ])


def build_tuned_baseline_search(config: dict):
    params = config['baseline']
    pipeline = build_baseline_pipeline(config)
    cv = StratifiedKFold(n_splits=int(params.get('cv_folds', 5)), shuffle=True, random_state=0)
    return GridSearchCV(
        estimator=pipeline,
        param_grid={'clf__var_smoothing': list(params.get('var_smoothing_grid', [params['var_smoothing']]))},
        scoring=params.get('scoring', 'roc_auc'),
        cv=cv,
        n_jobs=1,
        refit=True,
    )

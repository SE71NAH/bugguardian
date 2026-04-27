from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(config: dict) -> TfidfVectorizer:
    params = config['vectorizer']
    kwargs = {
        'ngram_range': tuple(params['ngram_range']),
        'min_df': params['min_df'],
        'max_df': params['max_df'],
        'sublinear_tf': params['sublinear_tf'],
        'stop_words': params['stop_words'],
    }
    if params.get('max_features') is not None:
        kwargs['max_features'] = params['max_features']
    return TfidfVectorizer(**kwargs)

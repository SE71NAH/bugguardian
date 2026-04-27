from bugguardian.explain import explain_linear_prediction
from bugguardian.proposed import build_proposed_pipeline


def test_explain_linear_prediction_returns_terms():
    config = {
        'vectorizer': {'ngram_range': [1, 2], 'min_df': 1, 'max_df': 1.0, 'sublinear_tf': True, 'stop_words': None},
        'proposed': {'solver': 'liblinear', 'max_iter': 200, 'class_weight': 'balanced', 'C': 1.0},
    }
    model = build_proposed_pipeline(config)
    model.fit(['training is slow', 'ui typo'], [1, 0])
    exp = explain_linear_prediction(model, 'training is very slow', top_k=3)
    assert 'top_terms' in exp

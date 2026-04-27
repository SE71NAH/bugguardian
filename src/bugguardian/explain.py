from __future__ import annotations

import numpy as np


def explain_linear_prediction(pipeline, text: str, top_k: int = 5):
    vectorizer = pipeline.named_steps['tfidf']
    classifier = pipeline.named_steps['clf']
    X = vectorizer.transform([text])
    probabilities = pipeline.predict_proba([text])[0]
    predicted_label = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    coef = classifier.coef_[0]
    contributions = X.multiply(coef).toarray()[0]
    if predicted_label == 0:
        contributions = -contributions
    active = np.where(contributions > 0)[0]
    ranked = active[np.argsort(contributions[active])[::-1]] if len(active) else np.array([], dtype=int)
    top_terms = [{'term': str(feature_names[i]), 'contribution': float(contributions[i])} for i in ranked[:top_k]]
    return {'predicted_label': predicted_label, 'confidence': confidence, 'top_terms': top_terms}

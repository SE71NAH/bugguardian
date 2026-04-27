from __future__ import annotations

from pathlib import Path

import joblib

from bugguardian.explain import explain_linear_prediction
from bugguardian.io_utils import save_json
from bugguardian.proposed import build_proposed_pipeline, build_tuned_proposed_search

from common import load_frame_and_config


def main():
    frame, config = load_frame_and_config()
    model = build_proposed_pipeline(config)
    model.fit(frame['text'].values, frame['label'].values)
    model_dir = Path(config['paths']['model_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / 'final_lr_pipeline.joblib'
    joblib.dump(model, model_path)
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    save_json({
        'best_params': {'clf__C': config['proposed']['C'], 'class_weight': config['proposed']['class_weight']},
        'best_cv_score': None,
    }, results_dir / 'final_model_metadata.json')
    examples = []
    for _, row in frame.sample(n=min(5, len(frame)), random_state=0).iterrows():
        exp = explain_linear_prediction(model, row['text'], top_k=config['evaluation']['explanation_top_k'])
        examples.append({
            'issue_id': row['issue_id'],
            'project': row['project'],
            'true_label': int(row['label']),
            'predicted_label': int(exp['predicted_label']),
            'confidence': exp['confidence'],
            'top_terms': exp['top_terms'],
        })
    save_json(examples, results_dir / 'example_explanations.json')
    print(f'Saved final model to {model_path}')


if __name__ == '__main__':
    main()

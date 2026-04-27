from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from .confidence import apply_abstention
from .explain import explain_linear_prediction
from .preprocess import clean_text


def build_parser():
    parser = argparse.ArgumentParser(description='BugGuardian CLI')
    subparsers = parser.add_subparsers(dest='command', required=True)
    predict_parser = subparsers.add_parser('predict', help='Predict on a single issue report')
    predict_parser.add_argument('--title', required=True)
    predict_parser.add_argument('--body', default='')
    predict_parser.add_argument('--model-path', required=True)
    predict_parser.add_argument('--threshold', type=float, default=0.70)
    predict_parser.add_argument('--top-k', type=int, default=5)
    predict_parser.add_argument('--json', action='store_true')
    return parser


def run_predict(args):
    model = joblib.load(Path(args.model_path))
    text = clean_text(f'{args.title} {args.body}')
    probabilities = model.predict_proba([text])
    decision = apply_abstention(probabilities, args.threshold)
    explanation = explain_linear_prediction(model, text, top_k=args.top_k)
    predicted_label = int(decision['predicted_label'][0])
    confidence = float(decision['confidence'][0])
    route = str(decision['decision'][0])
    label_name = 'performance_bug' if predicted_label == 1 else 'not_performance_bug'
    output = {
        'label': label_name,
        'confidence': round(confidence, 6),
        'decision': route,
        'top_terms': [item['term'] for item in explanation['top_terms']],
    }
    if args.json:
        print(json.dumps(output, indent=2))
    else:
        print(f'Label: {label_name}')
        print(f'Confidence: {confidence:.4f}')
        print(f'Decision: {route}')
        print('Top evidence terms: ' + (', '.join(output['top_terms']) if output['top_terms'] else 'None'))


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == 'predict':
        run_predict(args)


if __name__ == '__main__':
    main()

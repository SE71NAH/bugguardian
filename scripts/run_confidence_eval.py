from __future__ import annotations

from pathlib import Path

from bugguardian.evaluation import evaluate_confidence_thresholds, summarise_confidence
from bugguardian.proposed import build_proposed_pipeline, build_tuned_proposed_search

from common import load_frame_and_config


def main():
    frame, config = load_frame_and_config()
    results = evaluate_confidence_thresholds(
        frame,
        config['evaluation']['random_seeds'],
        config['evaluation']['test_size'],
        config['evaluation']['confidence_thresholds'],
        lambda: build_proposed_pipeline(config),
    )
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / 'confidence_thresholds.csv', index=False)
    summarise_confidence(results).to_csv(results_dir / 'confidence_thresholds_summary.csv', index=False)
    print('Wrote confidence-threshold results.')


if __name__ == '__main__':
    main()

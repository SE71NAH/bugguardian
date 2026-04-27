from __future__ import annotations

from pathlib import Path

from bugguardian.evaluation import evaluate_within_project, summarise_within_project
from bugguardian.proposed import build_proposed_pipeline, build_tuned_proposed_search

from common import load_frame_and_config


def main():
    frame, config = load_frame_and_config()
    results = evaluate_within_project(
        frame,
        config['evaluation']['random_seeds'],
        config['evaluation']['test_size'],
        {
            'proposed': lambda: build_proposed_pipeline(config),
            'ablation_no_class_weight': lambda: build_proposed_pipeline(config, class_weight=None),
        },
    )
    out_path = Path(config['paths']['results_dir']) / 'ablation_class_weight.csv'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    summarise_within_project(results).to_csv(Path(config['paths']['results_dir']) / 'ablation_class_weight_summary.csv', index=False)
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

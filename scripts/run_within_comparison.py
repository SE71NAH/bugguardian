from __future__ import annotations

from pathlib import Path

from bugguardian.evaluation import evaluate_within_project, summarise_within_project
from bugguardian.stats import paired_wilcoxon_from_results

from common import build_model_builders, load_frame_and_config


def main():
    frame, config = load_frame_and_config()
    results = evaluate_within_project(frame, config['evaluation']['random_seeds'], config['evaluation']['test_size'], build_model_builders(config))
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / 'within_project_comparison.csv', index=False)
    summary = summarise_within_project(results)
    summary.to_csv(results_dir / 'within_project_comparison_summary.csv', index=False)
    stats = paired_wilcoxon_from_results(results, metric='f1')
    stats.to_csv(results_dir / 'within_project_stats.csv', index=False)
    print(summary.to_string(index=False))
    print() 
    print(stats.to_string(index=False))


if __name__ == '__main__':
    main()

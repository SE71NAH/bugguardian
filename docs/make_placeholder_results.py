from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
results = ROOT / 'results'
results.mkdir(exist_ok=True)
(results / 'figures').mkdir(exist_ok=True)
(results / 'summaries').mkdir(exist_ok=True)

placeholders = {
    'within_project_comparison.csv': ['project', 'seed', 'model', 'train_size', 'test_size', 'precision', 'recall', 'f1'],
    'within_project_comparison_summary.csv': ['project', 'model', 'precision_mean', 'precision_std', 'recall_mean', 'recall_std', 'f1_mean', 'f1_std'],
    'within_project_stats.csv': ['project', 'metric', 'baseline_mean', 'proposed_mean', 'mean_difference', 'median_difference', 'wilcoxon_statistic', 'p_value'],
    'cross_project_results.csv': ['held_out_project', 'train_size', 'test_size', 'model', 'precision', 'recall', 'f1'],
    'confidence_thresholds.csv': ['project', 'seed', 'coverage', 'review_rate', 'auto_count', 'selective_precision', 'selective_recall', 'selective_f1', 'threshold'],
    'confidence_thresholds_summary.csv': ['project', 'threshold', 'coverage_mean', 'coverage_std', 'review_rate_mean', 'review_rate_std', 'selective_precision_mean', 'selective_precision_std', 'selective_recall_mean', 'selective_recall_std', 'selective_f1_mean', 'selective_f1_std'],
    'ablation_class_weight.csv': ['project', 'seed', 'model', 'train_size', 'test_size', 'precision', 'recall', 'f1'],
    'ablation_class_weight_summary.csv': ['project', 'model', 'precision_mean', 'precision_std', 'recall_mean', 'recall_std', 'f1_mean', 'f1_std'],
}
for name, cols in placeholders.items():
    path = results / name
    if not path.exists():
        pd.DataFrame(columns=cols).to_csv(path, index=False)
print('Ensured placeholder result files exist')

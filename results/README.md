# Results directory

This folder stores the raw CSV/JSON experiment outputs and the generated figures used by the repository.

Key points for interpretation:

- `within_project_comparison.csv` contains per-seed paired runs for both baseline and proposed models.
- `within_project_stats.csv` contains Wilcoxon signed-rank statistics computed on macro F1.
- `cross_project_results.csv` contains the leave-one-project-out results.
- `confidence_thresholds*.csv` store confidence-routing behaviour for the proposed model.
- `ablation_class_weight*.csv` compare the class-balanced model against the no-class-weight variant.
- The project identifier `incubator-mxnet` corresponds to MXNet in the report text.

If a file is missing, regenerate it with the matching script in `scripts/`.

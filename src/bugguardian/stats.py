from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_wilcoxon_from_results(results: pd.DataFrame, metric: str = 'f1') -> pd.DataFrame:
    rows = []
    for project, group in results.groupby('project'):
        pivot = group.pivot(index='seed', columns='model', values=metric)
        baseline = pivot['baseline'].values
        proposed = pivot['proposed'].values
        diff = proposed - baseline
        if len(diff) < 2 or np.allclose(diff, 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(proposed, baseline, zero_method='wilcox', alternative='two-sided')
        rows.append({
            'project': project,
            'metric': metric,
            'baseline_mean': float(np.mean(baseline)),
            'proposed_mean': float(np.mean(proposed)),
            'mean_difference': float(np.mean(diff)),
            'median_difference': float(np.median(diff)),
            'wilcoxon_statistic': float(statistic),
            'p_value': float(p_value),
        })
    return pd.DataFrame(rows)

from __future__ import annotations

import subprocess
import sys

STEPS = [
    'scripts/make_dataset_summary.py',
    'scripts/run_within_comparison.py',
    'scripts/run_cross_project.py',
    'scripts/run_confidence_eval.py',
    'scripts/run_ablation.py',
    'scripts/train_final_model.py',
    'scripts/make_figures.py',
]


def main():
    for step in STEPS:
        print(f'Running {step}...')
        subprocess.run([sys.executable, step], check=True)


if __name__ == '__main__':
    main()

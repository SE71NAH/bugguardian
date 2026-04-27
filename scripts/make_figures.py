from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_within_project_figure(results_dir: Path):
    path = results_dir / 'within_project_comparison_summary.csv'
    if not path.exists():
        return
    df = pd.read_csv(path)
    pivot = df.pivot(index='project', columns='model', values='f1_mean')
    ax = pivot.plot(kind='bar', rot=0)
    ax.set_ylabel('Macro F1')
    ax.set_title('Within-project mean macro F1')
    plt.tight_layout()
    plt.savefig(results_dir / 'figures' / 'within_project_f1.png', dpi=200)
    plt.close()


def save_cross_project_figure(results_dir: Path):
    path = results_dir / 'cross_project_results.csv'
    if not path.exists():
        return
    df = pd.read_csv(path)
    pivot = df.pivot(index='held_out_project', columns='model', values='f1')
    ax = pivot.plot(kind='bar', rot=0)
    ax.set_ylabel('Macro F1')
    ax.set_title('Cross-project leave-one-project-out macro F1')
    plt.tight_layout()
    plt.savefig(results_dir / 'figures' / 'cross_project_f1.png', dpi=200)
    plt.close()


def save_confidence_figure(results_dir: Path):
    path = results_dir / 'confidence_thresholds_summary.csv'
    if not path.exists():
        return
    df = pd.read_csv(path)
    overall = df.groupby('threshold')[['coverage_mean', 'selective_f1_mean']].mean().reset_index()
    fig, ax = plt.subplots()
    ax.plot(overall['threshold'], overall['coverage_mean'], marker='o', label='Coverage')
    ax.plot(overall['threshold'], overall['selective_f1_mean'], marker='o', label='Selective F1')
    ax.set_xlabel('Confidence threshold')
    ax.set_ylabel('Mean across projects')
    ax.set_title('Confidence threshold trade-off')
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / 'figures' / 'confidence_tradeoff.png', dpi=200)
    plt.close()


def main():
    results_dir = Path('results')
    (results_dir / 'figures').mkdir(parents=True, exist_ok=True)
    save_within_project_figure(results_dir)
    save_cross_project_figure(results_dir)
    save_confidence_figure(results_dir)
    print('Figure generation complete.')


if __name__ == '__main__':
    main()

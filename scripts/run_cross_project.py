from __future__ import annotations

from pathlib import Path

from bugguardian.evaluation import evaluate_cross_project

from common import build_model_builders, load_frame_and_config


def main():
    frame, config = load_frame_and_config()
    results = evaluate_cross_project(frame, build_model_builders(config))
    out_path = Path(config['paths']['results_dir']) / 'cross_project_results.csv'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    print(results.to_string(index=False))
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

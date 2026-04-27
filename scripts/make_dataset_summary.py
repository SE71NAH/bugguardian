from __future__ import annotations

from pathlib import Path

from bugguardian.config_utils import load_config
from bugguardian.data_loader import load_all_projects, make_data_summary


def main():
    config = load_config('config.yaml')
    frame = load_all_projects(config['paths']['raw_data_dir'], config['dataset']['project_files'], config['dataset']['text_fields'])
    summary = make_data_summary(frame)
    out_path = Path(config['paths']['results_dir']) / 'data_summary.csv'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(summary.to_string(index=False))
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

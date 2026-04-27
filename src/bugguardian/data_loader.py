from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import pandas as pd

from .preprocess import combine_fields

REQUIRED_COLUMNS = {'Title', 'Body', 'class'}


def load_project_csv(path: str | Path, project_name: str, text_fields: Iterable[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f'{path} is missing required columns: {sorted(missing)}')
    frame = frame.copy()
    frame['project'] = project_name
    frame['label'] = frame['class'].astype(int)
    frame['text'] = combine_fields(frame, text_fields)
    frame['issue_id'] = frame['project'] + '-' + frame['Number'].astype(str)
    return frame


def load_all_projects(raw_dir: str | Path, project_files: Dict[str, str], text_fields: Iterable[str]) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    frames = [
        load_project_csv(raw_dir / file_name, project_name, text_fields)
        for project_name, file_name in project_files.items()
    ]
    return pd.concat(frames, ignore_index=True)


def make_data_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = frame.groupby('project')['label'].agg(total='size', positive='sum').reset_index()
    summary['negative'] = summary['total'] - summary['positive']
    summary['positive_rate'] = summary['positive'] / summary['total']
    summary = summary[['project', 'total', 'positive', 'negative', 'positive_rate']]
    total_row = pd.DataFrame([{
        'project': 'TOTAL',
        'total': int(summary['total'].sum()),
        'positive': int(summary['positive'].sum()),
        'negative': int(summary['negative'].sum()),
        'positive_rate': float(summary['positive'].sum() / summary['total'].sum()),
    }])
    return pd.concat([summary, total_row], ignore_index=True)

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

HTML_RE = re.compile(r'<.*?>')
URL_RE = re.compile(r'https?://\S+|www\.\S+')
INLINE_CODE_RE = re.compile(r'`[^`]+`')
EMOJI_RE = re.compile(
    '['
    '\U0001F600-\U0001F64F'
    '\U0001F300-\U0001F5FF'
    '\U0001F680-\U0001F6FF'
    '\U0001F1E0-\U0001F1FF'
    '\U00002702-\U000027B0'
    '\U000024C2-\U0001F251'
    ']+',
    flags=re.UNICODE,
)
NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9(),.!?\'\`]|")
MULTISPACE_RE = re.compile(r'\s{2,}')


def clean_text(text: object) -> str:
    if pd.isna(text):
        text = ''
    text = str(text)
    text = HTML_RE.sub(' ', text)
    text = EMOJI_RE.sub(' ', text)
    text = URL_RE.sub(' URL ', text)
    text = INLINE_CODE_RE.sub(' CODE ', text)
    text = re.sub(r"[^A-Za-z0-9(),.!?\'\`]", ' ', text)
    text = re.sub(r"\'s", " 's", text)
    text = re.sub(r"\'ve", " 've", text)
    text = re.sub(r"\)", ' ) ', text)
    text = re.sub(r"\?", ' ? ', text)
    text = re.sub(r'\\', '', text)
    text = re.sub(r"\'", '', text)
    text = re.sub(r'\"', '', text)
    text = MULTISPACE_RE.sub(' ', text)
    return text.strip().lower()


def clean_series(series: pd.Series) -> pd.Series:
    return series.fillna('').astype(str).map(clean_text)


def combine_fields(frame: pd.DataFrame, fields: Iterable[str]) -> pd.Series:
    parts = []
    for field in fields:
        if field not in frame.columns:
            raise KeyError(f'Missing expected text field: {field}')
        parts.append(clean_series(frame[field]))
    combined = parts[0]
    for part in parts[1:]:
        combined = combined + ' ' + part
    return combined.str.strip()

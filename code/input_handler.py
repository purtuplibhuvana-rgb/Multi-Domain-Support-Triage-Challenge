"""Input loading for support tickets."""

from __future__ import annotations

from typing import Dict, Generator, Tuple

import pandas as pd
from utils import detect_columns


def load_tickets(csv_path: str) -> Tuple[Generator[Dict[str, str], None, None], Dict[str, str]]:
    """Load CSV, auto-detect columns, return generator and mapping."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"No tickets found in CSV: {csv_path}")

    id_col, text_col = detect_columns(df.columns)
    if not text_col:
        raise ValueError(f"No issue text column found in CSV: {csv_path}")

    mapping = {"ticket_id_column": id_col, "issue_text_column": text_col}

    def _generator() -> Generator[Dict[str, str], None, None]:
        for idx, row in df.iterrows():
            raw_id = row[id_col] if id_col and id_col in df.columns else idx + 1
            raw_text = row[text_col] if text_col in df.columns else ""
            ticket_id = str(raw_id) if not pd.isna(raw_id) else str(idx + 1)
            issue_text = "" if pd.isna(raw_text) else str(raw_text)
            yield {"ticket_id": ticket_id, "issue_text": issue_text}

    return _generator(), mapping

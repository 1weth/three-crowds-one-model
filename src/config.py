"""Project-wide paths and analysis constants.

All paths are derived from this file's location, so the code runs on any
machine as long as the repository layout is kept:

    dsga1007-project/
        src/        <- this file lives here
        data/raw/
        data/processed/
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES = PROJECT_ROOT / "figures"

ARENA_RAW = DATA_RAW / "arena" / "arena_text_overall.parquet"

# Analysis window.
START_DATE = "2024-01-01"
# LMArena switched every model to a new display name around 2026-10-15
# (e.g. "claude-3-opus-20240229" -> "Claude 3 Opus (20240229)") and
# recomputed vote counts at the same time. Cutting the panel just before the
# switch avoids double-counting and artificial jumps in vote_count.
ARENA_CUTOFF = "2026-10-13"

# Weekly bins end on Sunday; all three layers use the same convention.
WEEK_FREQ = "W-SUN"

"""Arena pipeline: official leaderboard snapshots -> weekly family panel.

Output (data/processed/arena_weekly.parquet), one row per (week, family):
    new_votes      votes cast that week on the family's models (attention signal)
    n_models       number of the family's models on the leaderboard
    best_rating    rating of the family's best model that week
    best_rank      rank of the family's best model that week

Also produces an event table with the date each release first appeared on Arena.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import ARENA_CUTOFF, ARENA_RAW, DATA_PROCESSED, START_DATE, WEEK_FREQ
from registry import EVENTS, assign_family


def load_overall(path=ARENA_RAW) -> pd.DataFrame:
    """Load the 'overall' text leaderboard and restrict it to the analysis window."""
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["leaderboard_publish_date"])
    window = (df["date"] >= START_DATE) & (df["date"] <= ARENA_CUTOFF)
    return df.loc[window].reset_index(drop=True)


def add_family(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the canonical family ID; rows of untracked models are dropped."""
    # Map unique (name, org) pairs once instead of once per row (~50k rows)
    pairs = df[["model_name", "organization"]].drop_duplicates()
    pairs["family"] = [assign_family(n, o) for n, o in zip(pairs["model_name"], pairs["organization"])]
    out = df.merge(pairs, on=["model_name", "organization"], how="left")
    return out.dropna(subset=["family"]).reset_index(drop=True)


MAX_GAP_DAYS = 21  # longer gaps between a model's snapshots = de-listed then re-listed


def add_new_votes(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cumulative vote_count into votes gained since the model's previous snapshot.

    Rules (each fixes an artifact seen in the raw data):
    - A model's FIRST snapshot contributes 0 new votes. Its initial count mostly
      comes from anonymous pre-release testing, and models that are re-listed
      or renamed (e.g. 'claude-opus-4-6' -> 'claude-opus-4-6-high') would
      otherwise appear with their whole history as a one-week spike.
    - Differences over gaps longer than MAX_GAP_DAYS are dropped (re-listing).
    - Negative differences (vote recounts) are clipped to zero.
    """
    df = df.sort_values(["model_name", "date"]).copy()
    by_model = df.groupby("model_name")
    df["new_votes"] = by_model["vote_count"].diff()
    df["gap_days"] = by_model["date"].diff().dt.days

    df["new_votes"] = df["new_votes"].fillna(0).clip(lower=0)
    df.loc[df["gap_days"] > MAX_GAP_DAYS, "new_votes"] = 0
    return df


def spread_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Spread each snapshot's new votes evenly over the days since the previous snapshot.

    Snapshots arrive every ~4 days but irregularly, so summing raw differences
    per week gives a saw-tooth (weeks with no snapshot look like zero votes).
    Returns one row per (date, family) with the daily vote rate.
    """
    rows = df[(df["new_votes"] > 0) & (df["gap_days"] > 0)]
    gaps = rows["gap_days"].astype(int).to_numpy()

    # Repeat each row once per day in its gap; offsets 0..gap-1 count back from the snapshot
    repeated = rows.loc[rows.index.repeat(gaps), ["date", "family", "new_votes"]]
    offsets = np.concatenate([np.arange(g) for g in gaps])
    repeated["date"] = repeated["date"].to_numpy() - pd.to_timedelta(offsets, unit="D")
    repeated["new_votes"] = repeated["new_votes"].to_numpy() / np.repeat(gaps, gaps)

    return repeated.groupby(["date", "family"], as_index=False)["new_votes"].sum()


def to_week(dates: pd.Series) -> pd.Series:
    """Map dates to the Sunday that ends their week (shared weekly grid)."""
    return dates.dt.to_period(WEEK_FREQ).dt.end_time.dt.normalize()


def weekly_family_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate snapshot rows to one row per (week, family)."""
    df = df.copy()
    df["week"] = to_week(df["date"])

    daily = spread_daily(df)
    daily["week"] = to_week(daily["date"])
    votes = daily.groupby(["week", "family"])["new_votes"].sum()

    panel = (
        df.groupby(["week", "family"])
        .agg(n_models=("model_name", "nunique"),
             best_rating=("rating", "max"),
             best_rank=("rank", "min"))
        .join(votes, how="outer")
        .reset_index()
    )
    # Weeks with no snapshot for a family become explicit zeros / gaps
    full_index = pd.MultiIndex.from_product(
        [pd.date_range(panel["week"].min(), panel["week"].max(), freq=WEEK_FREQ),
         panel["family"].unique()],
        names=["week", "family"],
    )
    panel = panel.set_index(["week", "family"]).reindex(full_index).reset_index()
    panel["new_votes"] = panel["new_votes"].fillna(0)
    return panel


def event_first_appearance(df: pd.DataFrame) -> pd.DataFrame:
    """For each release event, find when its models first appeared on Arena."""
    names = df[["model_name", "date"]].copy()
    names["name_lc"] = names["model_name"].str.lower()

    rows = []
    for ev in EVENTS:
        pattern = re.compile(ev.arena_pattern)
        hit = names[names["name_lc"].map(lambda s: pattern.search(s) is not None)]
        first_seen = hit["date"].min() if not hit.empty else pd.NaT
        rows.append({
            "family": ev.family,
            "event": ev.label,
            "release": pd.Timestamp(ev.release),
            "arena_first_seen": first_seen,
            "matched_models": sorted(hit["model_name"].unique()),
        })
    events = pd.DataFrame(rows)
    events["arena_lag_days"] = (events["arena_first_seen"] - events["release"]).dt.days
    return events


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    raw = load_overall()
    tracked = add_new_votes(add_family(raw))
    panel = weekly_family_panel(tracked)
    events = event_first_appearance(tracked)

    panel.to_parquet(DATA_PROCESSED / "arena_weekly.parquet", index=False)
    events.to_csv(DATA_PROCESSED / "arena_events.csv", index=False)

    print(f"snapshot rows kept: {len(tracked):,} / {len(raw):,}")
    print(tracked.groupby("family")["model_name"].nunique().sort_values(ascending=False))
    print(events[["event", "release", "arena_first_seen", "arena_lag_days"]].to_string(index=False))


if __name__ == "__main__":
    main()

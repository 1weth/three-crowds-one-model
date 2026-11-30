"""Wikipedia pipeline: daily pageviews per family -> weekly family panel.

Steps
1. Resolve each family's Wikipedia titles with the MediaWiki API:
   follow redirects to the canonical article and collect every title that
   redirects into it (former names such as "Bard (chatbot)" -> "Gemini (chatbot)").
2. Fetch daily pageviews (human users only) for every title.
   The pageviews API counts views under the exact title requested, so a
   renamed article's history is split across titles: we sum them.
3. Aggregate to one row per (week, family).

Outputs
    data/raw/wikipedia/titles.json           family -> resolved titles
    data/processed/wiki_daily.parquet        (date, family, views)
    data/processed/wiki_weekly.parquet       (week, family, views)
"""
from __future__ import annotations

import functools
import hashlib
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from config import DATA_PROCESSED, DATA_RAW, START_DATE, WEEK_FREQ
from registry import FAMILIES

# Wikimedia rejects requests without a descriptive User-Agent
HEADERS = {"User-Agent": "DSGA1007-ThreeCrowds/1.0 (NYU course project; qw2167@nyu.edu)"}
MEDIAWIKI_API = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS_API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia.org/all-access/user/{title}/daily/{start}/{end}"
)

WIKI_RAW = DATA_RAW / "wikipedia"
CACHE_DIR = WIKI_RAW / "cache"


# --------------------------------------------------------------------------- #
# Decorators: on-disk caching and rate limiting
# --------------------------------------------------------------------------- #
def disk_cache(cache_dir: Path) -> Callable:
    """Cache a function's JSON-serializable result on disk, keyed by its arguments.

    Re-running the pipeline then costs no network calls.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key_src = json.dumps([func.__name__, args, kwargs], sort_keys=True, default=str)
            path = cache_dir / f"{func.__name__}_{hashlib.md5(key_src.encode()).hexdigest()}.json"
            if path.exists():
                return json.loads(path.read_text())
            result = func(*args, **kwargs)
            cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result))
            return result
        return wrapper
    return decorator


def rate_limited(min_interval: float) -> Callable:
    """Ensure at least `min_interval` seconds between consecutive calls."""
    def decorator(func: Callable) -> Callable:
        last_call = [0.0]  # mutable cell shared by every call of this wrapper

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            wait = min_interval - (time.monotonic() - last_call[0])
            if wait > 0:
                time.sleep(wait)
            last_call[0] = time.monotonic()
            return func(*args, **kwargs)
        return wrapper
    return decorator


@rate_limited(0.5)
def _get_json(url: str, params: dict | None = None, retries: int = 6) -> dict | None:
    """GET a JSON endpoint with retries on rate limiting; None if the page has no data."""
    for attempt in range(retries):
        resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 404:          # title exists but has no views in range
            return None
        if resp.status_code == 429:          # too many requests: back off and retry
            # honor the server's Retry-After header when present, else exponential backoff
            retry_after = resp.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
            print(f"[429] rate limited, sleeping {wait}s (attempt {attempt + 1}/{retries})")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Gave up after {retries} retries: {url}")


# --------------------------------------------------------------------------- #
# Step 1: title resolution
# --------------------------------------------------------------------------- #
@disk_cache(CACHE_DIR)
def resolve_title(title: str) -> dict:
    """Return the canonical article for `title` and all titles redirecting to it.

    Result: {"canonical": str | None, "redirects": [str, ...]}
    canonical is None when no such article exists.
    """
    params = {
        "action": "query", "titles": title, "redirects": 1,
        "prop": "redirects", "rdnamespace": 0, "rdlimit": "max",
        "format": "json", "formatversion": 2,
    }
    redirects: list[str] = []
    canonical = None
    while True:
        data = _get_json(MEDIAWIKI_API, params=params)
        page = data["query"]["pages"][0]
        if page.get("missing"):
            return {"canonical": None, "redirects": []}
        canonical = page["title"]
        redirects += [r["title"] for r in page.get("redirects", [])]
        if "continue" not in data:          # more than 500 redirects -> paginate
            break
        params.update(data["continue"])
    return {"canonical": canonical, "redirects": sorted(set(redirects))}


def resolve_family_titles() -> dict[str, list[str]]:
    """Map each family to the full, de-duplicated list of titles to fetch."""
    titles: dict[str, list[str]] = {}
    for fam in FAMILIES:
        found: set[str] = set()
        for t in fam.wiki_titles:
            res = resolve_title(t)
            if res["canonical"] is None:
                print(f"[warn] {fam.fid}: Wikipedia article '{t}' not found, skipped")
                continue
            found.add(res["canonical"])
            found.update(res["redirects"])
        titles[fam.fid] = sorted(found)
    return titles


# --------------------------------------------------------------------------- #
# Step 2: pageviews
# --------------------------------------------------------------------------- #
@disk_cache(CACHE_DIR)
def fetch_daily_views(title: str, start: str, end: str) -> list[list]:
    """Daily human pageviews of one exact title: [[YYYY-MM-DD, views], ...]."""
    url = PAGEVIEWS_API.format(
        title=requests.utils.quote(title.replace(" ", "_"), safe=""),
        start=start, end=end,
    )
    data = _get_json(url)
    if data is None:
        return []
    return [[item["timestamp"][:8], item["views"]] for item in data["items"]]


def build_daily(titles: dict[str, list[str]], start: str, end: str) -> pd.DataFrame:
    """Sum daily views over all titles of each family."""
    frames, failed = [], []
    for fid, family_titles in titles.items():
        for t in family_titles:
            try:
                rows = fetch_daily_views(t, start, end)
            except RuntimeError:
                # failures are not cached, so a re-run retries only these titles
                failed.append(t)
                continue
            if rows:
                df = pd.DataFrame(rows, columns=["date", "views"])
                df["family"] = fid
                df["title"] = t
                frames.append(df)
    if failed:
        print(f"[warn] {len(failed)} titles failed (re-run to retry them): {failed}")
    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"], format="%Y%m%d")
    return daily.groupby(["date", "family"], as_index=False)["views"].sum()


# --------------------------------------------------------------------------- #
# Step 3: weekly panel
# --------------------------------------------------------------------------- #
def weekly_panel(daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily views to the shared weekly grid (weeks end on Sunday)."""
    weekly = (
        daily.set_index("date")
        .groupby("family")["views"]
        .resample(WEEK_FREQ).sum()
        .reset_index()
        .rename(columns={"date": "week"})
    )
    return weekly[["week", "family", "views"]]


def main() -> None:
    WIKI_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(START_DATE).strftime("%Y%m%d")
    end = (date.today() - timedelta(days=1)).strftime("%Y%m%d")

    titles = resolve_family_titles()
    (WIKI_RAW / "titles.json").write_text(json.dumps(titles, indent=2))
    for fid, ts in titles.items():
        print(f"{fid:9s} {len(ts):3d} titles  e.g. {ts[:3]}")

    daily = build_daily(titles, start, end)
    weekly = weekly_panel(daily)
    daily.to_parquet(DATA_PROCESSED / "wiki_daily.parquet", index=False)
    weekly.to_parquet(DATA_PROCESSED / "wiki_weekly.parquet", index=False)

    print("\ntotal views per family (millions):")
    print((daily.groupby("family")["views"].sum() / 1e6).round(2).sort_values(ascending=False))


if __name__ == "__main__":
    main()

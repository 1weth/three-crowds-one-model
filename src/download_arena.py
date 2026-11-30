"""Download the LMArena text leaderboard (all historical snapshots) from Hugging Face.

Saves the 'overall' category to data/raw/arena/arena_text_overall.parquet,
which is the input of arena.py.
"""
from datasets import load_dataset

from config import ARENA_RAW


def main() -> None:
    ARENA_RAW.parent.mkdir(parents=True, exist_ok=True)

    # 'full' split = every published leaderboard snapshot, not just the latest
    ds = load_dataset("lmarena-ai/leaderboard-dataset", "text", split="full")
    df = ds.to_pandas()

    overall = df[df["category"] == "overall"]
    overall.to_parquet(ARENA_RAW, index=False)
    print(f"saved {len(overall):,} rows "
          f"({overall['leaderboard_publish_date'].min()} -> {overall['leaderboard_publish_date'].max()}) "
          f"to {ARENA_RAW}")


if __name__ == "__main__":
    main()

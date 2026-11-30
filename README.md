# Three Crowds, One Model

**How LLM attention propagates across the public, enthusiasts, and researchers (2024–2026)**

DS-GA 1007 Programming for Data Science · Fall 2026 · Group OK: Osborn (Qiyao) Wang, Kevin Hong

Every large language model is judged by three crowds that barely overlap, and each leaves a public trace:

| Crowd | Source | Signal |
|---|---|---|
| General public | Wikipedia pageviews | weekly human views of each family's article(s) |
| Enthusiasts / developers | LMArena leaderboard | weekly new head-to-head votes |
| Researchers | arXiv metadata | weekly number of papers mentioning the family |

We put the three signals on one weekly time axis for 12 model families and ask:

- **Q1 Propagation:** after a release, which crowd reacts first, and how many weeks later do the others follow? (event study over 31 releases)
- **Q2 Open-weight premium:** do open-weight models get more attention in any layer? (descriptive)
- **Q3 Single-crowd stars:** which families are hot in one layer only? (share of each layer's attention)

## Repository layout

```
src/
  config.py           paths and analysis constants (all relative to the repo)
  registry.py         ModelRegistry: 12 families, matching rules per source, 31 release events
  download_arena.py   download the LMArena leaderboard snapshots
  arena.py            Arena snapshots -> weekly family panel + first-appearance per release
  wiki.py             Wikipedia pageviews with redirect stitching -> weekly family panel
  arxiv.py            arXiv metadata -> weekly family mention counts        (in progress)
  analysis.py         join the layers, Q1-Q3 analysis, figures
tests/
  test_registry.py    unit tests for the Arena and arXiv matching rules
figures/              output figures
data/                 created by the scripts, not tracked in git
```

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Reproduce

Run from `src/`, in this order:

```bash
cd src
python3 download_arena.py   # ~1 min
python3 arena.py
python3 wiki.py             # ~2 min on first run, cached afterwards
python3 arxiv.py            # needs the arXiv snapshot, see Data sources
python3 analysis.py         # writes figures/ and summary CSVs to data/processed/
```

Tests:

```bash
python3 -m pytest -q tests
```

## Data sources

- LMArena leaderboard snapshots: <https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset> (config `text`, split `full`, category `overall`)
- Wikimedia Pageviews API: <https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/examples/page-metrics.html>
- arXiv metadata snapshot: <https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot> (mirror of <https://www.kaggle.com/datasets/Cornell-University/arxiv>)

## Data-cleaning notes

- **Arena renaming:** around 2026-10-15 LMArena gave every model a new display name and recomputed vote counts, so the Arena panel stops at 2026-10-13.
- **Arena vote counts are cumulative:** we use growth between consecutive snapshots, spread evenly over the days between snapshots. A model's first snapshot adds no votes, because re-listed or renamed models would otherwise show up as one-week spikes.
- **Wikipedia renames:** the pageviews API counts views under the exact title requested, so we resolve every redirect into each article (e.g. `Bard (chatbot)` -> `Gemini (chatbot)`) and sum their views.
- **Ambiguous names in abstracts:** the arXiv regexes avoid known false positives such as `O(1)` (vs. o1), *grokking* (vs. Grok), generalized linear models (vs. GLM) and minimax optimization (vs. MiniMax); see `tests/test_registry.py`.

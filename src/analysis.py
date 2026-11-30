"""Join the three layers and answer Q1-Q3.

Inputs (data/processed/), one row per (week, family):
    arena_weekly.parquet    column `new_votes`   (enthusiasts)
    wiki_weekly.parquet     column `views`       (public)
    arxiv_weekly.parquet    column `mentions`    (researchers; optional until ready)

Figures are written to figures/.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ARENA_CUTOFF, DATA_PROCESSED, FIGURES, START_DATE
from registry import EVENTS, FAMILIES, FAMILY_BY_ID


@dataclass(frozen=True)
class Layer:
    """One of the three crowds and where its weekly signal lives."""

    key: str
    label: str
    file: str
    column: str
    color: str


LAYERS = (
    Layer("public", "Public (Wikipedia views)", "wiki_weekly.parquet", "views", "#C8572A"),
    Layer("enthusiasts", "Enthusiasts (Arena votes)", "arena_weekly.parquet", "new_votes", "#2F64C8"),
    Layer("researchers", "Researchers (arXiv mentions)", "arxiv_weekly.parquet", "mentions", "#1F7A6C"),
)

# Event window in weeks relative to the release week
PRE_WEEKS, POST_WEEKS = 4, 12


# --------------------------------------------------------------------------- #
# Joining
# --------------------------------------------------------------------------- #
def load_panel() -> pd.DataFrame:
    """Wide panel: index (week, family), one column per available layer."""
    frames = []
    for layer in LAYERS:
        path = DATA_PROCESSED / layer.file
        if not path.exists():
            print(f"[info] {layer.file} not found yet, layer '{layer.key}' skipped")
            continue
        df = pd.read_parquet(path)[["week", "family", layer.column]]
        frames.append(df.rename(columns={layer.column: layer.key}).set_index(["week", "family"]))

    panel = pd.concat(frames, axis=1, join="outer").reset_index()
    panel["week"] = pd.to_datetime(panel["week"])
    in_window = (panel["week"] >= START_DATE) & (panel["week"] <= ARENA_CUTOFF)
    return panel.loc[in_window].sort_values(["family", "week"]).reset_index(drop=True)


def available_layers(panel: pd.DataFrame) -> list[Layer]:
    return [layer for layer in LAYERS if layer.key in panel.columns]


# --------------------------------------------------------------------------- #
# Q1: event study
# --------------------------------------------------------------------------- #
def event_windows(panel: pd.DataFrame) -> pd.DataFrame:
    """Stack every event's window into long format.

    Each (event, layer) curve is divided by its own window total, so curves of
    families with very different absolute attention become comparable and a
    zero pre-release baseline (a brand-new family) is not a problem.
    Columns: event, family, layer, k (weeks since release), share
    """
    rows = []
    for ev in EVENTS:
        release_week = pd.Timestamp(ev.release).to_period("W-SUN").end_time.normalize()
        fam = panel[panel["family"] == ev.family].set_index("week")
        weeks = pd.date_range(release_week - pd.Timedelta(weeks=PRE_WEEKS),
                              release_week + pd.Timedelta(weeks=POST_WEEKS), freq="W-SUN")
        for layer in available_layers(panel):
            series = fam[layer.key].reindex(weeks)
            total = series.sum(skipna=True)
            if series.isna().mean() > 0.25 or total <= 0:
                continue  # window mostly outside the data, or no signal at all
            share = (series / total).fillna(0).to_numpy()
            for k, value in zip(range(-PRE_WEEKS, POST_WEEKS + 1), share):
                rows.append({"event": ev.label, "family": ev.family,
                             "layer": layer.key, "k": k, "share": value})
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, stat=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of `stat` (vectorized resampling)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = stat(values[idx], axis=1)
    return tuple(np.quantile(boot, [alpha / 2, 1 - alpha / 2]))


def time_to_peak(windows: pd.DataFrame) -> pd.DataFrame:
    """Week (k >= 0) at which each event's attention peaks, per layer, with bootstrap CI."""
    post = windows[windows["k"] >= 0]
    peaks = post.loc[post.groupby(["event", "layer"])["share"].idxmax(), ["event", "layer", "k"]]
    summary = []
    for layer, grp in peaks.groupby("layer"):
        k = grp["k"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(k, stat=np.median)
        summary.append({"layer": layer, "n_events": len(k), "median_peak_week": np.median(k),
                        "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(summary)


def plot_event_study(windows: pd.DataFrame, peaks: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for layer in LAYERS:
        grp = windows[windows["layer"] == layer.key]
        if grp.empty:
            continue
        by_k = grp.pivot_table(index="k", columns="event", values="share")
        mean = by_k.mean(axis=1)
        ci = np.array([bootstrap_ci(row.dropna().to_numpy()) for _, row in by_k.iterrows()])
        ax.plot(mean.index, mean.values, color=layer.color, lw=2.5, label=layer.label)
        ax.fill_between(mean.index, ci[:, 0], ci[:, 1], color=layer.color, alpha=0.15)
        med = peaks.loc[peaks["layer"] == layer.key, "median_peak_week"]
        if not med.empty:
            ax.axvline(med.iloc[0], color=layer.color, ls=":", lw=1.5)

    ax.axvline(0, color="#333333", lw=1)
    ax.set_xlabel("Weeks since release")
    ax.set_ylabel("Share of the event window's attention")
    ax.set_title(f"Who reacts first? Mean response to {windows['event'].nunique()} releases "
                 "(95% bootstrap CI; dotted = median peak week)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_event_study.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Q2 and Q3: attention shares
# --------------------------------------------------------------------------- #
def layer_shares(panel: pd.DataFrame) -> pd.DataFrame:
    """Each family's share of its layer's total attention over the whole window.

    Shares are non-negative and sum to 1 within a layer, so layers measured in
    different units become comparable.
    """
    keys = [layer.key for layer in available_layers(panel)]
    totals = panel.groupby("family")[keys].sum()
    return totals / totals.sum()


def plot_ternary(shares: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Ternary plot: where each family's attention profile sits among the three crowds."""
    keys = ["public", "enthusiasts", "researchers"]
    if not all(k in shares.columns for k in keys):
        print("[info] ternary plot needs all three layers; drawing the two-layer version instead")
        plot_two_layer_shares(shares)
        return
    # Relative over-representation in each layer, rescaled to sum to 1 per family
    profile = shares[keys].div(shares[keys].sum(axis=1), axis=0)
    # Barycentric -> 2-D: public at bottom-left, enthusiasts bottom-right, researchers top
    x = profile["enthusiasts"] + 0.5 * profile["researchers"]
    y = (np.sqrt(3) / 2) * profile["researchers"]
    size = panel.groupby("family")["enthusiasts"].sum().reindex(profile.index)
    size = 200 + 1200 * size / size.max()

    fig, ax = plt.subplots(figsize=(8, 7.5))
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(corners[:, 0], corners[:, 1], color="#555555", lw=1)
    ax.scatter([1 / 2], [np.sqrt(3) / 6], marker="+", color="#999999", s=120)  # equal split
    for fid in profile.index:
        fam = FAMILY_BY_ID[fid]
        color = "#5B2A86" if fam.openness == "open" else "#C8572A"
        ax.scatter(x[fid], y[fid], s=size[fid], color=color, alpha=0.6, edgecolor="white")
        ax.annotate(fam.display, (x[fid], y[fid]), ha="center", va="center", fontsize=9)
    ax.text(-0.03, -0.05, "Public", ha="right", fontsize=11)
    ax.text(1.03, -0.05, "Enthusiasts", ha="left", fontsize=11)
    ax.text(0.5, np.sqrt(3) / 2 + 0.03, "Researchers", ha="center", fontsize=11)
    ax.text(0.02, 0.8, "orange = closed, purple = open\nsize = Arena votes\n+ = equal split",
            fontsize=9, color="#555555", va="top")
    ax.set_title("Single-crowd stars: relative attention profile per family", pad=36)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_ternary.png", dpi=200)
    plt.close(fig)


def plot_two_layer_shares(shares: pd.DataFrame) -> None:
    """Fallback for Q3 while only two layers exist: public share vs enthusiast share.

    Points above the diagonal get relatively more public than enthusiast attention.
    """
    x = shares["enthusiasts"] * 100
    y = shares["public"] * 100
    fig, ax = plt.subplots(figsize=(7.5, 7))
    lims = [min(x.min(), y.min()) * 0.6, max(x.max(), y.max()) * 1.6]
    ax.plot(lims, lims, color="#999999", ls="--", lw=1)
    for fid in shares.index:
        fam = FAMILY_BY_ID[fid]
        color = "#5B2A86" if fam.openness == "open" else "#C8572A"
        ax.scatter(x[fid], y[fid], s=120, color=color, alpha=0.7, edgecolor="white")
        ax.annotate(fam.display, (x[fid], y[fid]), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Share of Arena votes (%, log)")
    ax.set_ylabel("Share of Wikipedia views (%, log)")
    ax.set_title("Public vs enthusiast attention (above diagonal = public-heavy)\n"
                 "orange = closed, purple = open")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_two_layer.png", dpi=200)
    plt.close(fig)


def plot_openness(shares: pd.DataFrame) -> None:
    """Q2: attention share by openness, one panel per layer (descriptive; n = 12 families)."""
    layers = [layer for layer in LAYERS if layer.key in shares.columns]
    fig, axes = plt.subplots(1, len(layers), figsize=(4 * len(layers), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    openness = pd.Series({f.fid: f.openness for f in FAMILIES}).reindex(shares.index)
    for ax, layer in zip(axes, layers):
        for j, group in enumerate(["closed", "open"]):
            vals = shares.loc[openness == group, layer.key] * 100
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(j + jitter, vals, color=layer.color, alpha=0.75)
            ax.hlines(vals.median(), j - 0.25, j + 0.25, color="#222222", lw=2)
            for xi, (fid, v) in zip(j + jitter, vals.items()):
                ax.annotate(FAMILY_BY_ID[fid].display, (xi, v), fontsize=7,
                            xytext=(4, 0), textcoords="offset points", va="center")
        ax.set_xticks([0, 1], ["Closed", "Open-weight"])
        ax.set_yscale("log")
        ax.set_title(layer.label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of layer's attention (%, log scale)")
    fig.suptitle("Open-weight premium? (bar = median)")
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_openness.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Overview: three-layer timeline
# --------------------------------------------------------------------------- #
def plot_timeline(panel: pd.DataFrame,
                  families=("gpt", "claude", "gemini", "deepseek", "qwen", "llama")) -> None:
    """Small multiples, each layer scaled to its own max within the family (display only)."""
    fig, axes = plt.subplots(len(families), 1, figsize=(11, 2 * len(families)), sharex=True)
    for ax, fid in zip(axes, families):
        fam = panel[panel["family"] == fid].set_index("week")
        for layer in available_layers(panel):
            s = fam[layer.key]
            ax.plot(s.index, s / s.max(), color=layer.color, lw=1.6, label=layer.label)
        for ev in (e for e in EVENTS if e.family == fid):
            ax.axvline(pd.Timestamp(ev.release), color="#888888", ls="--", lw=0.8)
        ax.set_ylabel(FAMILY_BY_ID[fid].display, rotation=0, ha="right", va="center")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02))
    axes[0].set_title("Three crowds over time (each series scaled to its own max; dashed = releases)",
                      pad=28)
    fig.tight_layout()
    fig.savefig(FIGURES / "timeline.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    panel.to_parquet(DATA_PROCESSED / "panel_weekly.parquet", index=False)
    print(f"panel: {panel['week'].nunique()} weeks x {panel['family'].nunique()} families, "
          f"layers = {[l.key for l in available_layers(panel)]}")

    windows = event_windows(panel)
    peaks = time_to_peak(windows)
    windows.to_csv(DATA_PROCESSED / "q1_event_windows.csv", index=False)
    peaks.to_csv(DATA_PROCESSED / "q1_time_to_peak.csv", index=False)
    print("\nQ1 time to peak (weeks after release):")
    print(peaks.round(2).to_string(index=False))
    plot_event_study(windows, peaks)

    shares = layer_shares(panel)
    shares.to_csv(DATA_PROCESSED / "q3_layer_shares.csv")
    print("\nShare of each layer's attention (%):")
    print((shares * 100).round(1).sort_values(shares.columns[0], ascending=False).to_string())
    plot_ternary(shares, panel)
    plot_openness(shares)
    plot_timeline(panel)
    print(f"\nfigures written to {FIGURES}")


if __name__ == "__main__":
    main()

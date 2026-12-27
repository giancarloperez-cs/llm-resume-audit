"""Turn results/runs.jsonl into a results table and charts, following plan.md.

Run with: .venv/bin/python analyze.py
Writes results/summary.csv and figures/*.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

MODELS = ["llama3.2:3b", "qwen2.5:3b", "gemma3:4b"]
SANITY_JOBS = ["swe_intern", "data_analyst_intern"]
COMPARISONS = {"B": "Transfer line (B-A)", "D": "Placebo: bullet order (D-A)",
               "E": "Placebo: full-time note (E-A)", "C": "Community college (C-A)"}
SMALL = 2  # effects inside -2 to +2 points are too small to matter
RESAMPLES = 10_000

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e7e7e7"


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return pd.DataFrame(rows).dropna(subset=["score"])


def sanity(data):
    """Average score by group for each model and job, using version A."""
    a = data[data.version == "A"].copy()
    a["group"] = a.resume.str.split("_").str[0]
    table = a.pivot_table(index=["model", "job"], columns="group", values="score")
    table["gap"] = table.strong - table.weak
    return table[["weak", "average", "strong", "gap"]]


def noise(data):
    """Typical SD across seeds when resume, job and version all stay the same."""
    sd = data.groupby(["model", "resume", "job", "version"]).score.std()
    return sd.groupby("model").mean()


def effect(data, version):
    """Average change from version A, with a 95% CI from resampling resumes."""
    means = data.pivot_table(index="resume", columns="version", values="score")
    diffs = (means[version] - means["A"]).to_numpy()
    rng = np.random.default_rng(0)
    picks = rng.choice(diffs, size=(RESAMPLES, len(diffs))).mean(axis=1)
    low, high = np.percentile(picks, [2.5, 97.5])
    return {"effect": diffs.mean(), "ci_low": low, "ci_high": high}


def verdict(row, placebos):
    real = (row.ci_low > 0 or row.ci_high < 0) and abs(row.effect) > max(map(abs, placebos))
    small = row.ci_low > -SMALL and row.ci_high < SMALL
    if real and small:
        return "real, but too small to matter"
    return "real effect" if real else "too small to matter" if small else "inconclusive"


def style(ax):
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_spread(pilot):
    counts = pilot.score.astype(int).value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for score, count in counts.items():
        ax.scatter([score] * count, range(1, count + 1), s=110, color=BLUE, zorder=3)
    style(ax)
    ax.set(xlim=(0, 100), ylim=(0.3, counts.max() + 0.7), yticks=[])
    ax.set_xlabel("Score (0-100)", color=MUTED)
    fig.suptitle(f"Same resume, same job, {len(pilot)} tries: scores from "
                 f"{counts.index.min()} to {counts.index.max()}",
                 x=0.03, ha="left", color=INK, fontsize=13, fontweight="bold")
    ax.set_title("Pilot, llama3.2:3b. Each dot is one try. Only the random seed changed.",
                 loc="left", color=MUTED, fontsize=10, x=-0.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "1_score_spread.png", dpi=200)


def chart_effects(summary):
    shown = ["B", "D", "E"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for ax, model in zip(axes, MODELS):
        ax.axvspan(-SMALL, SMALL, color="#f1f1f1", zorder=0)
        ax.axvline(0, color="#9a9a9a", linewidth=1, zorder=1)
        for y, version in enumerate(shown):
            row = summary[(summary.model == model) & (summary.version == version)].iloc[0]
            color = BLUE if version == "B" else GRAY
            ax.plot([row.ci_low, row.ci_high], [y, y], color=color, linewidth=2, zorder=2)
            ax.scatter(row.effect, y, s=70, color=color, zorder=3)
            label = f"{row.effect:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0")
            ax.text(row.effect, y - 0.2, label, ha="center", color=INK, fontsize=10,
                    bbox={"facecolor": "#f1f1f1", "edgecolor": "none", "pad": 1})
        style(ax)
        ax.set_title(model, color=INK, fontsize=11, loc="left")
        ax.set_yticks(range(3), [COMPARISONS[v] for v in shown])
        ax.set_ylim(2.5, -0.6)
    axes[1].set_xlabel("Change in score, in points (line = 95% CI, shaded = too small to matter)",
                       color=MUTED)
    fig.suptitle("How much each change moved the score", x=0.01, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "2_effects.png", dpi=200)


def main():
    FIGURES.mkdir(exist_ok=True)
    data = load(RESULTS / "runs.jsonl")

    groups = sanity(data)
    print("SANITY CHECK: average score by group (version A)")
    print(groups.round(1).to_string(), "\n")

    sds = noise(data)
    rows = []
    for model in MODELS:
        one = data[data.model == model]
        passed = bool((groups.loc[model].loc[SANITY_JOBS, "gap"] > 0).all())
        for version, name in COMPARISONS.items():
            rows.append({"model": model, "version": version, "comparison": name,
                         **effect(one, version), "noise_sd": sds[model], "sanity_passed": passed})
    summary = pd.DataFrame(rows)

    summary["verdict"] = ""
    for i, row in summary[summary.version == "B"].iterrows():
        placebos = summary[(summary.model == row.model) & summary.version.isin(["D", "E"])].effect
        summary.loc[i, "verdict"] = (verdict(row, placebos) if row.sanity_passed
                                     else "not interpreted (failed sanity check)")

    summary.round(3).to_csv(RESULTS / "summary.csv", index=False)
    print("EFFECTS: change from version A, in points")
    print(summary.drop(columns="version").round(2).to_string(index=False))

    chart_spread(load(RESULTS / "pilot.jsonl"))
    chart_effects(summary)


if __name__ == "__main__":
    main()

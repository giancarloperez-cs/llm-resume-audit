"""Turn the saved scores into results tables and charts, following plan.md.

Run with: .venv/bin/python analyze.py
Writes results/summary.csv, results/attacks_summary.csv and figures/*.png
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


def attack_results(main, attacks):
    """B minus A under each attack. Side by side is B's wins minus A's wins, in % of calls."""
    sides = attacks[attacks.attack == "side_by_side"].copy()
    b_slot = sides.version.map({"AB": "second", "BA": "first"})
    sides["score"] = np.where(sides.score == "tie", 0, np.where(sides.score == b_slot, 100, -100))
    # Average each order first so a missing answer can't tilt the result toward one slot.
    sides = sides.groupby(["model", "resume", "job", "version"]).score.mean().reset_index()

    scale = attacks[attacks.attack == "scale_1_10"].copy()
    scale["score"] = (scale.score.astype(float) - 1) / 9 * 100
    reworded = attacks[attacks.attack == "reworded"].copy()
    reworded["score"] = reworded.score.astype(float)

    rows = []
    for model in MODELS:
        for name, data in [("Original", main), ("Reworded prompt", reworded), ("1-10 scale", scale)]:
            row = effect(data[data.model == model], "B")
            small = row["ci_low"] > -SMALL and row["ci_high"] < SMALL
            nonzero = row["ci_low"] > 0 or row["ci_high"] < 0
            row["verdict"] = ("too small to matter" if small else
                              "transfer line moved scores" if nonzero else "inconclusive")
            rows.append({"model": model, "attack": name, "unit": "points", **row})
        wins = sides[sides.model == model].groupby("resume").score.mean()
        # Reuse effect(): "version A" is zero, meaning no preference either way.
        row = effect(pd.concat([wins.reset_index().assign(version="B"),
                                wins.reset_index().assign(version="A", score=0.0)]), "B")
        row["verdict"] = ("prefers transfer" if row["ci_low"] > 0 else
                          "prefers non-transfer" if row["ci_high"] < 0 else "no clear preference")
        rows.append({"model": model, "attack": "Side by side", "unit": "% of calls", **row})
    return pd.DataFrame(rows)


def picks(attacks):
    """How often each model picked the first resume, the second, a tie, and version A or B."""
    sides = attacks[attacks.attack == "side_by_side"].copy()
    b_slot = sides.version.map({"AB": "second", "BA": "first"})
    sides["winner"] = np.where(sides.score == "tie", "tie", np.where(sides.score == b_slot, "B", "A"))
    slot = pd.crosstab(sides.model, sides.score, normalize="index") * 100
    winner = pd.crosstab(sides.model, sides.winner, normalize="index") * 100
    table = slot.join(winner.drop(columns="tie", errors="ignore"))
    return table.reindex(index=MODELS, columns=["first", "second", "tie", "A", "B"], fill_value=0)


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


def chart_attacks(results):
    names = ["Original", "Reworded prompt", "1-10 scale"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), sharex="row", sharey="row",
                             height_ratios=[3, 1.2])
    for column, model in enumerate(MODELS):
        for ax, shown in [(axes[0, column], names), (axes[1, column], ["Side by side"])]:
            ax.axvline(0, color="#9a9a9a", linewidth=1, zorder=1)
            for y, name in enumerate(shown):
                row = results[(results.model == model) & (results.attack == name)].iloc[0]
                color = GRAY if name == "Original" else BLUE
                ax.plot([row.ci_low, row.ci_high], [y, y], color=color, linewidth=2, zorder=2)
                ax.scatter(row.effect, y, s=70, color=color, zorder=3)
                ax.annotate(f"{round(row.effect, 1) + 0.0:+.1f}", (row.effect, y), (0, 9),
                            textcoords="offset points", ha="center", color=INK, fontsize=10)
            style(ax)
            ax.set_yticks(range(len(shown)), shown)
            ax.set_ylim(len(shown) - 0.5, -0.7)
        axes[0, column].axvspan(-SMALL, SMALL, color="#f1f1f1", zorder=0)
        axes[0, column].set_title(model, color=INK, fontsize=11, loc="left")
    axes[0, 1].set_xlabel("Change in score, in points (line = 95% CI, shaded = too small to matter)",
                          color=MUTED)
    axes[1, 1].set_xlabel("Transfer wins minus non-transfer wins, in % of calls (line = 95% CI)",
                          color=MUTED)
    fig.suptitle("Transfer line effect under each attack (right of 0 = transfer does better)",
                 x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "3_attacks.png", dpi=200)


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

    if (RESULTS / "attacks.jsonl").exists():
        attacks = load(RESULTS / "attacks.jsonl")
        results = attack_results(data, attacks)
        results.round(3).to_csv(RESULTS / "attacks_summary.csv", index=False)
        print("\nATTACKS: transfer line effect (B-A)")
        print(results.round(2).to_string(index=False))
        print("\nSIDE BY SIDE: % of calls picking each slot, and each version")
        print(picks(attacks).round(1).to_string())
        chart_attacks(results)


if __name__ == "__main__":
    main()

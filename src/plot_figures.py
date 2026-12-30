"""Figures of both experiments and of their comparison, drawn only from the analysis tables.

Usage: python src/plot_figures.py

Changes and gaps are in percentage points (pp). Red/blue mean increase/decrease, not
better/worse. Dots are the ten seeds, which share one test set.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
import pandas as pd                                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm    # noqa: E402
from matplotlib.lines import Line2D                                    # noqa: E402

from compare_designs import FOLDERS                                    # noqa: E402
from design import RESULTS                                             # noqa: E402
from pipeline import publish                                           # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
VIOLET, GREEN = "#6a4ce2", "#008a17"                      # groups A and B
DIVERGING = LinearSegmentedColormap.from_list("change", ["#1757ac", "#84b9f3", "#efefef",
                                                         "#f3a3a0", "#b92a2c"])
SHARES, RATES = [.7, .6, .5], [.15, .2, .3]
NAMES = {.7: "70/30", .6: "60/40", .5: "50/50"}
TITLES = {"abs_eod": "|EOD|", "abs_fprd": "|FPRD|", "ba": "Balanced Accuracy",
          "eod": "EOD = TPR$_B$ − TPR$_A$", "fprd": "FPRD = FPR$_B$ − FPR$_A$"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                     "axes.edgecolor": AXIS, "axes.linewidth": .8, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 300,
                     "pdf.fonttype": 42})
# Wording of each design: the rate is a share of one column or of all predictor cells.
TEXT = {"single_feature": {"title": "{}", "size": 10, "rate": "r = {:.0%}", "columns": "r = 20%",
                           "axis": "Overall missingness rate in LIMIT_BAL (training)"},
        "all_features": {"title": "All features: {}", "size": 9,
                         "rate": "{:.0%} of all predictor cells", "columns": "20% of cells",
                         "axis": "Missing share of all cells of the 22 predictors (training)"}}
MARKERS = {"equal": "^", "moderate": "o", "high": "D"}
ORDER = {"equal": 0, "moderate": 1, "high": 2}
DESIGNS = {"single_feature": (-.2, "#8a7400", "LIMIT_BAL only"),
           "all_features": (.2, "#b3268a", "All 22 predictors")}


def save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", facecolor="white")
    fig.savefig(folder / f"{name}.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.set_axisbelow(True)


def dots(ax, x: float, values, color: str, marker: str = "o") -> None:
    """Ten seeds in seed order, with a bar at their mean."""
    values = list(values)
    offsets = [x + .012 * (i - (len(values) - 1) / 2) for i in range(len(values))]
    ax.scatter(offsets, values, s=11, color=color, alpha=.55, linewidth=0, marker=marker)
    ax.plot([x - .1, x + .1], [sum(values) / len(values)] * 2, color=color, linewidth=2.2,
            solid_capstyle="round", zorder=3)


def heatmaps(summary: pd.DataFrame, contrast: str, scenarios: list[str], name: str,
             title: str, text: dict, folder: Path) -> None:
    metrics = ["abs_eod", "abs_fprd", "ba"]
    data = summary[(summary.contrast == contrast)].set_index(
        ["metric", "share_a", "rate", "scenario"])
    limit = 100 * summary[summary.metric.isin(metrics)]["mean"].abs().max()  # both figures
    fig, axes = plt.subplots(3, 1, figsize=(6.9, 5.1), layout="constrained")
    columns = [(r, s) for r in RATES for s in scenarios]
    for ax, metric in zip(axes, metrics):
        cells = [[data.loc[(metric, w, r, s)] for r, s in columns] for w in SHARES]
        image = ax.imshow([[100 * c["mean"] for c in line] for line in cells], cmap=DIVERGING,
                          norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        for i, line in enumerate(cells):
            for j, c in enumerate(line):
                dark = abs(100 * c["mean"]) > .72 * limit
                mean = f"{100 * c['mean']:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00")
                ax.text(j, i, f"{mean}\n{c.n_positive}↑ {c.n_negative}↓",
                        ha="center", va="center", fontsize=7, color="white" if dark else INK)
        ax.set_xticks(range(len(columns)), [s.capitalize() for _, s in columns])
        ax.set_yticks(range(3), [NAMES[w] for w in SHARES])
        ax.set_title(f"Change in {TITLES[metric]} (pp)", loc="left")
        ax.spines[:].set_visible(False)
        ax.set_xticks([x - .5 for x in range(1, len(columns))], minor=True)
        ax.set_yticks([.5, 1.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for k in range(1, 3):
            ax.axvline(k * len(scenarios) - .5, color="white", linewidth=6)
    for k, r in enumerate(RATES):
        axes[0].annotate(text["rate"].format(r), ((k + .5) / 3, 1.22), xycoords="axes fraction",
                         ha="center", color=INK, fontsize=9)
    fig.supylabel("Training representation, women/men", fontsize=8, color=MUTED)
    bar = fig.colorbar(image, ax=axes, shrink=.6, pad=.02)
    bar.set_label("Mean paired change (pp)")
    bar.outline.set_visible(False)
    fig.suptitle(text["title"].format(title), x=.01, ha="left", fontsize=text["size"])
    save(fig, folder, name)


def interaction(effects: pd.DataFrame, text: dict, folder: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.5), sharex=True, sharey="row",
                             layout="constrained")
    data = effects[effects.contrast == "vs_equal"]
    styles = {"moderate": (-.17, BLUE, "o"), "high": (.17, ORANGE, "D")}
    for line, metric in zip(axes, ["abs_eod", "abs_fprd"]):
        for ax, rate in zip(line, RATES):
            ax.axhline(0, color=MUTED, linewidth=.9)
            for scenario, (shift, color, marker) in styles.items():
                part = data[(data.metric == metric) & (data.rate == rate)
                            & (data.scenario == scenario)]
                means = [100 * part[part.share_a == w].value.mean() for w in SHARES]
                ax.plot([i + shift for i in range(3)], means, color=color, linewidth=1,
                        alpha=.8)
                for i, w in enumerate(SHARES):
                    dots(ax, i + shift, 100 * part[part.share_a == w].sort_values("seed").value,
                         color, marker)
            clean(ax)
            ax.set_xticks(range(3), [NAMES[w] for w in SHARES])
        line[0].set_ylabel(f"Change in {TITLES[metric]} (pp)")
    for ax, rate in zip(axes[0], RATES):
        ax.set_title(text["rate"].format(rate))
    fig.supxlabel("Training representation, women/men", fontsize=8, color=MUTED)
    fig.legend([Line2D([], [], color=c, marker=m, markersize=4, linewidth=1.5)
                for _, c, m in styles.values()], ["Moderate − Equal", "High − Equal"],
               loc="outside upper right", ncols=2, frameon=False)
    fig.suptitle(text["title"].format("Unequal vs Equal missingness, by representation"), x=.01,
                 ha="left", fontsize=text["size"])
    save(fig, folder, "change_vs_equal_by_seed")


def group_rates(seeds: pd.DataFrame, text: dict, folder: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.5), sharex=True, sharey="row",
                             layout="constrained")
    columns = [("baseline", 0.0), ("equal", .2), ("moderate", .2), ("high", .2)]
    styles = {"A": (-.15, VIOLET, "o"), "B": (.15, GREEN, "D")}
    for line, rate_name in zip(axes, ["tpr", "fpr"]):
        for ax, w in zip(line, SHARES):
            for i, (scenario, rate) in enumerate(columns):
                part = seeds[(seeds.share_a == w) & (seeds.scenario == scenario)
                             & (seeds.rate == rate)].sort_values("seed")
                for g, (shift, color, marker) in styles.items():
                    dots(ax, i + shift, 100 * part[f"{rate_name}_{g}"], color, marker)
            clean(ax)
            ax.set_xticks(range(4), ["Complete", "Equal", "Moderate", "High"])
    axes[0, 0].set_ylabel("TPR: defaults detected (%)")
    axes[1, 0].set_ylabel("FPR: payers flagged (%)")
    for ax, w in zip(axes[0], SHARES):
        ax.set_title(f"{NAMES[w]} women/men")
    fig.legend([Line2D([], [], color=c, marker=m, markersize=4, linewidth=1.5)
                for _, c, m in styles.values()], ["A: women", "B: men"],
               loc="outside upper right", ncols=2, frameon=False)
    fig.suptitle(text["title"].format(f"Group error rates, complete data and {text['columns']}"),
                 x=.01, ha="left", fontsize=text["size"])
    fig.supxlabel("Vertical axes do not start at zero", fontsize=7, color=MUTED)
    save(fig, folder, "group_rates")


def signed_gaps(seeds: pd.DataFrame, text: dict, folder: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.9), sharex=True, sharey=True,
                             layout="constrained")
    columns = [("baseline", 0.0)] + [(s, r) for r in RATES for s in ("equal", "moderate", "high")]
    colors = {"baseline": MUTED, "equal": AQUA, "moderate": BLUE, "high": ORANGE}
    marks = {"baseline": "s", "equal": "^", "moderate": "o", "high": "D"}
    for line, metric in zip(axes, ["eod", "fprd"]):
        for ax, w in zip(line, SHARES):
            ax.axhline(0, color=MUTED, linewidth=.9)
            for i, (scenario, rate) in enumerate(columns):
                part = seeds[(seeds.share_a == w) & (seeds.scenario == scenario)
                             & (seeds.rate == rate)].sort_values("seed")
                x = i + (0 if i == 0 else .5 * ((i - 1) // 3 + 1))
                values = 100 * part[metric]
                ax.scatter([x + .05 * (k - 4.5) for k in range(10)], values, s=8, alpha=.55,
                           color=colors[scenario], linewidth=0, marker=marks[scenario])
                ax.plot([x - .35, x + .35], [values.mean()] * 2, color=colors[scenario],
                        linewidth=2.2)
            clean(ax)
            ax.set_xticks([0, 2.5, 6, 9.5], ["None", "15%", "20%", "30%"])
        line[0].set_ylabel(f"{TITLES[metric]} (pp)")
    for ax, w in zip(axes[0], SHARES):
        ax.set_title(f"{NAMES[w]} women/men")
    fig.supxlabel(text["axis"], fontsize=8, color=MUTED)
    fig.legend([Line2D([], [], color=colors[s], marker=marks[s], markersize=4, linewidth=1.5)
                for s in colors], ["Complete", "Equal", "Moderate", "High"],
               loc="outside upper right", ncols=4, frameon=False)
    fig.suptitle(text["title"].format("Signed gaps"), x=.01, ha="left", fontsize=text["size"])
    save(fig, folder, "signed_gaps")


def compare(effects: dict, metrics: dict, name: str, title: str, folder: Path) -> None:
    """Rows: reference (complete, Equal). Columns: metrics. Every cell of the grid is shown."""
    fig, axes = plt.subplots(2, len(metrics), figsize=(6.9, 4.1), sharex=True, sharey=True,
                             layout="constrained")
    for line, (contrast, label) in zip(axes, (("vs_baseline", "vs complete data"),
                                              ("vs_equal", "vs Equal, same rate"))):
        for ax, metric in zip(line, metrics):
            ax.axhline(0, color=MUTED, linewidth=.9)
            for design, (shift, color, _) in DESIGNS.items():
                e = effects[design]
                e = e[(e.contrast == contrast) & (e.metric == metric)]
                for i, w in enumerate(SHARES):
                    part = e[e.share_a == w].sort_values(
                        ["scenario", "rate"], key=lambda x: x.map(ORDER).fillna(x))
                    step = .3 / (len(part) - 1)
                    for k, c in enumerate(part.itertuples()):
                        focal = c.rate == .2 and c.scenario == "high" and contrast == "vs_equal"
                        ax.scatter(i + shift + step * (k - (len(part) - 1) / 2), 100 * c.mean,
                                   s=17, marker=MARKERS[c.scenario], color=color, zorder=3,
                                   alpha=1 if focal else .62, linewidth=.9 if focal else 0,
                                   edgecolor=INK if focal else "none")
            clean(ax)
            ax.set_xticks(range(3), [NAMES[w] for w in SHARES])
            if contrast == "vs_equal":
                ax.set_xlabel("Women/men in training", fontsize=7)
        line[0].set_ylabel(f"Mean change (pp)\n{label}")
    for ax, text in zip(axes[0], metrics.values()):
        ax.set_title(text)
    handles = [Line2D([], [], color=c, marker="s", linestyle="", markersize=5, label=text)
               for _, c, text in DESIGNS.values()]
    handles += [Line2D([], [], color=MUTED, marker=m, linestyle="", markersize=4.5,
                       label=s.capitalize()) for s, m in MARKERS.items()]
    handles.append(Line2D([], [], color="white", marker="D", linestyle="", markersize=4.5,
                          markeredgecolor=INK, label="High vs Equal, 20%"))
    fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False,
               fontsize=7, columnspacing=1, handletextpad=.3)
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    save(fig, folder, name)


def main() -> None:
    folder = RESULTS / "figures"
    if folder.exists():
        raise SystemExit(f"{folder} already exists; not overwriting")
    tables = {design: {n: pd.read_csv(path / "tables" / f"{n}.csv")
                       for n in ("seed_metrics", "effects_by_seed", "effects_summary")}
              for design, path in FOLDERS.items()}
    with publish(folder) as draft:
        for design, table in tables.items():
            out, text = draft / design, TEXT[design]
            out.mkdir()
            heatmaps(table["effects_summary"], "vs_baseline", ["equal", "moderate", "high"],
                     "change_vs_complete", "Incomplete vs complete training data", text, out)
            heatmaps(table["effects_summary"], "vs_equal", ["moderate", "high"],
                     "change_vs_equal", "Unequal vs Equal missingness at the same rate", text, out)
            interaction(table["effects_by_seed"], text, out)
            group_rates(table["seed_metrics"], text, out)
            signed_gaps(table["seed_metrics"], text, out)
        out = draft / "comparison"
        out.mkdir()
        effects = {design: table["effects_summary"] for design, table in tables.items()}
        compare(effects, {m: TITLES[m] for m in ("ba", "abs_eod", "abs_fprd")}, "fairness_gaps",
                "Performance and fairness gaps: two missingness designs", out)
        compare(effects, {"tpr_A": "TPR, women", "tpr_B": "TPR, men", "fpr_A": "FPR, women",
                          "fpr_B": "FPR, men"}, "group_rates",
                "Group error rates: two missingness designs", out)
    print(f"Figures in {folder}")


if __name__ == "__main__":
    main()

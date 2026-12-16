#!/usr/bin/env python3
"""
make_figures.py -- the two figures for the results that had none.

fig_decomposition : which of the two changes moved Table II (published ->
                    corrected setting -> + matched data), per method.
fig_reward_ablation: the same arms under four rewards, ordered by weight on the
                    saturated network term.

Both are slope charts on ONE axis (energy, J) with the hand-designed controller
as a vertical reference, because the claim in each case is "this point moved to
there", and a slope chart encodes exactly that. No dual axis, no stacked bars.

Marker SHAPE carries the series as well as colour, so the figures survive
greyscale printing and colour-vision deficiency; the palette is Okabe-Ito, the
reference CVD-safe qualitative set.

Reads the shipped result json so the figures cannot drift from the tables.
Usage: make_figures.py <results/tables dir> <output dir>
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Both figures go in a single column of a two-column IEEE page, which is 3.5 in.
# They used to be drawn at 6.4 in and placed at \columnwidth, so LaTeX scaled
# them by 0.55 and rendered every 8 pt label at 4.4 pt. The geometry is set
# here instead, and the type stays the size it was. FIGWIDE=1 restores the old
# double-column drawing for a single-column or poster layout.
COL, DCOL = 3.5, 6.4
WIDE = bool(int(os.environ.get("FIGWIDE", "0")))
if not WIDE:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "figure.dpi": 300, "savefig.dpi": 300,
    })

OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "grey": "#555555"}
NAMES = {"iql": "IQL", "dqn": "DQN+CQL", "dueling": "Dueling+CQL",
         "ddqn": "DDQN", "bc": "BC"}
ORDER = ["iql", "dqn", "dueling", "bc", "ddqn"]



def published(tdir):
    """The pre-correction Table II, read from one file rather than transcribed
    into each script. results/tables/published_table2.json carries the
    provenance: these are the only numbers here not derived from a shipped
    per-evaluation json, so they live in exactly one place."""
    import json as _j
    return _j.load(open(os.path.join(tdir, "published_table2.json")))["rows"]

def rows(path):
    d = json.load(open(path))
    return {r["algo"]: r for r in d["rows"]}, d["hand_mean_J"]


def style(ax, hand, title, xlabel="station energy over the window (J)"):
    ax.axvline(hand, color=OK["grey"], ls="--", lw=1.2, zorder=1)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NAMES[a] for a in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    # A sentence-long title does not fit in 3.5 in at a readable size, and the
    # caption already says it, so one column gets no in-figure title.
    if WIDE:
        ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="x", color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(y=0.18)          # keep the first and last row off the frame edge
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig_decomposition(tdir, out):
    iso, hand = rows(os.path.join(tdir, "table2_published_reeval.json"))
    mat, _ = rows(os.path.join(tdir, "table2_matched.json"))
    fig, ax = plt.subplots(figsize=(DCOL, 3.4) if WIDE else (COL, 2.5))
    PUBLISHED = published(tdir)
    series = [("published", PUBLISHED, OK["grey"], "o"),
              ("+ corrected setting", {a: iso[a]["E"] for a in iso}, OK["orange"], "s"),
              ("+ matched data", {a: mat[a]["E"] for a in mat}, OK["blue"], "^")]
    for y, a in enumerate(ORDER):
        xs = [s[1][a] for s in series]
        ax.plot(xs, [y] * len(xs), color="#BBBBBB", lw=1.4, zorder=2)
    for lab, vals, col, mk in series:
        ax.scatter([vals[a] for a in ORDER], range(len(ORDER)), s=46, color=col,
                   marker=mk, label=lab, zorder=3, edgecolor="white", linewidth=0.8)
    # the two crossovers are the point of the figure: label their config share
    if WIDE:
        # the two crossovers are the point of the figure: label their config share
        for a, share in (("dqn", 95), ("dueling", 91)):  # 91.44 % at full precision
            y = ORDER.index(a)
            ax.annotate(f"{share}% of the move\nis the setting",
                        xy=(iso[a]["E"], y), xytext=(iso[a]["E"] - 46, y + 0.42),
                        fontsize=7.5, color=OK["orange"],
                        arrowprops=dict(arrowstyle="-", color=OK["orange"], lw=0.7))
        ax.annotate("published and corrected coincide:\nthe setting is inert for IQL ($-0.1$ J)",
                    xy=(109.5, 0), xytext=(176, 0.02), fontsize=7.5,
                    color=OK["grey"], va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=OK["grey"], lw=0.7))
    else:
        # Two call-outs of two lines each need about half the width of one
        # column. Both facts are in the caption, which is where a reader of a
        # 9-page submission looks for them anyway, so the panel keeps the
        # share labels only, set beside the point they belong to.
        for a, share in (("dqn", 95), ("dueling", 91)):
            y = ORDER.index(a)
            ax.annotate(f"{share}%", xy=(iso[a]["E"], y),
                        xytext=(iso[a]["E"] - 4, y - 0.34), fontsize=6.5,
                        color=OK["orange"], ha="right", va="center")
    style(ax, hand, "Which change moved Table II: the evaluation setting, not the data")
    if WIDE:
        ax.text(hand - 3, -0.62, "hand-designed free choice", fontsize=7.5,
                color=OK["grey"], ha="right", va="center")
    else:
        ax.text(hand - 3, -0.58, "hand-designed", fontsize=6.5,
                color=OK["grey"], ha="right", va="center")
    ax.legend(frameon=False, fontsize=8 if WIDE else 6.5, loc="upper center",
              ncol=3, bbox_to_anchor=(0.5, -0.26 if WIDE else -0.34),
              handletextpad=0.4, columnspacing=1.6 if WIDE else 0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_decomposition.{ext}"), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    return "fig_decomposition"


def fig_reward(tdir, out):
    pre = {p: rows(os.path.join(tdir, f"table_preset_{p}.json"))
           for p in ("throughput", "balanced", "energy")}
    mat, hand = rows(os.path.join(tdir, "table2_matched.json"))
    fig, ax = plt.subplots(figsize=(DCOL, 3.4) if WIDE else (COL, 2.6))
    series = [("Eq. (1), energy stated separately", {a: mat[a]["E"] for a in mat},
               OK["blue"], "D"),
              (r"inherited, $w_{net}=0.25$", {a: pre["throughput"][0][a]["E"] for a in ORDER},
               OK["green"], "o"),
              (r"inherited, $w_{net}=0.35$", {a: pre["balanced"][0][a]["E"] for a in ORDER},
               OK["orange"], "s"),
              (r"inherited, $w_{net}=0.60$", {a: pre["energy"][0][a]["E"] for a in ORDER},
               OK["red"], "^")]
    for y, a in enumerate(ORDER):
        xs = [s[1][a] for s in series]
        ax.plot(xs, [y] * len(xs), color="#BBBBBB", lw=1.4, zorder=2)
    for lab, vals, col, mk in series:
        ax.scatter([vals[a] for a in ORDER], range(len(ORDER)), s=44, color=col,
                   marker=mk, label=lab, zorder=3, edgecolor="white", linewidth=0.8)
    if WIDE:
        ax.annotate("BC ignores the reward:\nall four within 2.6 J",
                    xy=(218.5, ORDER.index("bc")), xytext=(150, ORDER.index("bc")),
                    fontsize=7.5, color=OK["grey"], ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=OK["grey"], lw=0.7))
    style(ax, hand, "Only Eq. (1) puts three methods below the hand-designed controller")
    ax.text(hand - 3, -0.68, "hand-designed free choice" if WIDE else "hand-designed",
            fontsize=7.5 if WIDE else 6.5, color=OK["grey"], ha="right",
            va="center")
    ax.legend(frameon=False, fontsize=7.5 if WIDE else 6.5, loc="upper center",
              ncol=2, bbox_to_anchor=(0.5, -0.24 if WIDE else -0.34),
              handletextpad=0.4, columnspacing=2.0 if WIDE else 1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_reward_ablation.{ext}"), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    return "fig_reward_ablation"


if __name__ == "__main__":
    tdir = sys.argv[1] if len(sys.argv) > 1 else "results/tables"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures/new"
    os.makedirs(out, exist_ok=True)
    for f in (fig_decomposition(tdir, out), fig_reward(tdir, out)):
        print(f"wrote {out}/{f}.pdf and .png")

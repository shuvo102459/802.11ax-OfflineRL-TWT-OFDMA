#!/usr/bin/env python3
"""
make_results_figures.py -- the results figure set.

The paper had one results figure. The comparable literature carries five to
seven: the reference DRL/TWT paper (Maksud et al.) uses a topology sketch, a TWT
timeline, two architecture diagrams, training reward curves, training metrics
across reward presets, and a multi-metric evaluation comparison across presets
and policies. The ns-3 TWT study reports energy per bit, throughput and 95th
percentile latency, swept over station count.

This builds the four that our data supports and the paper is missing:

  fig_pareto      energy vs throughput for all 14 arms, with the frontier.
                  THE standard figure in this literature; shows at a glance that
                  three learned arms dominate the tuned controller.
  fig_perfit      every one of the 50 trained fits as a point, not a mean.
                  Agarwal et al. (NeurIPS'21) argue point estimates hide what
                  matters; this is the paper's 30/30-vs-0/20 claim made visible.
  fig_ablation    four metrics x four rewards x five methods (Maksud's Fig. 7
                  shape), so the reward ablation is not energy-only.
  fig_training    validation reward and FQE value against epoch, mean +- sd over
                  the ten seeds (Maksud's Fig. 5 shape).

House style, applied to all: one axis per claim, no dual scales, marker SHAPE
redundant with colour so the figures survive greyscale and CVD, Okabe-Ito
palette, IEEE column widths (3.5 in single, 7.16 in double).
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COL, DCOL = 3.5, 7.16
# The paper targets a 9-page limit, so the two multi-panel figures are drawn
# one column wide. Set FIGWIDE=1 to get the original double-column layout.
WIDE = bool(int(os.environ.get("FIGWIDE", "0")))
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "grey": "#555555"}
NM = {"iql": "IQL", "dqn": "DQN+CQL", "dueling": "Dueling+CQL",
      "ddqn": "DDQN", "bc": "BC"}
ORDER = ["iql", "dueling", "dqn", "ddqn", "bc"]
ALGO_C = {"iql": OK["blue"], "dueling": OK["green"], "dqn": OK["sky"],
          "ddqn": OK["red"], "bc": OK["purple"]}
SHORT = {"iql": "IQL", "dueling": "Dueling\n+CQL", "dqn": "DQN\n+CQL",
         "ddqn": "DDQN", "bc": "BC"}
# One column gives each of the five bar groups about 18 pt of x axis, which
# no two-line name fits horizontally, so at COL the names go on one line
# and tilt. Tilted labels read along their own baseline, so the width they
# need is the projection, not the string.
SHORT_COL = {"iql": "IQL", "dueling": "Duel+CQL", "dqn": "DQN+CQL",
             "ddqn": "DDQN", "bc": "BC"}
ALGO_M = {"iql": "D", "dueling": "o", "dqn": "s", "ddqn": "^", "bc": "v"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
})

# The nine non-learned scenarios, from Table I of the paper (their runs predate
# the per-evaluation json shipped here, exactly like published_table2.json).
BASELINES = [
    ("No TWT, no OFDMA",    441.1, 24.95, False),
    ("Static TWT",          173.3, 21.03, False),
    ("Static TWT+OFDMA",    282.2, 19.82, True),
    ("Random TWT",          171.1, 14.47, False),
    ("Random TWT+OFDMA",    228.5, 13.51, True),
    ("OFDMA only",          477.8, 24.30, True),
    ("Random joint",        198.8, 14.29, True),
    ("Hand-designed, on",   265.5, 18.37, True),
    ("Hand-designed, free", 166.5, 19.22, False),
]


def rows(tdir, name):
    d = json.load(open(os.path.join(tdir, f"{name}.json")))
    return {r["algo"]: r for r in d["rows"]}, d["hand_mean_J"]


def save(fig, out, name, tight=True):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        kw = {"bbox_inches": "tight"} if tight else {}
        fig.savefig(os.path.join(out, f"{name}.{ext}"), **kw)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


# ---------------------------------------------------------------- fig_pareto
def fig_pareto(tdir, out):
    mat, H = rows(tdir, "table2_matched")
    fig, ax = plt.subplots(figsize=(DCOL * 0.54, 3.0))
    bx = [b[1] for b in BASELINES]; by = [b[2] for b in BASELINES]
    ax.scatter(bx, by, s=24, facecolor="white", edgecolor=OK["grey"],
               linewidth=0.9, marker="o", zorder=3, label="non-learned (9)")
    # label only the scenarios the argument needs; the four random/static
    # low-throughput points are named once as a group instead of four times.
    LBL = {"No TWT, no OFDMA": (0, 7, "center"), "OFDMA only": (-4, -10, "right"),
           "Static TWT": (4, 4, "left"), "Hand-designed, on": (6, 10, "left"),
           "Hand-designed, free": (0, -13, "center")}
    for nm, x, y, _ in BASELINES:
        if nm not in LBL:
            continue
        dx, dy, ha = LBL[nm]
        ax.annotate(nm, (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=5.8, color=OK["grey"], ha=ha,
                    weight="bold" if "free" in nm else "normal")
    ax.annotate("random / static\nvariants", (198, 13.9), xytext=(0, -16),
                textcoords="offset points", fontsize=5.8, color=OK["grey"],
                ha="center")
    for a in ORDER:
        r = mat[a]
        # Dueling+CQL (145.5 J) and DQN+CQL (146.4 J) are 0.9 J apart and would
        # hide one another; the dueling marker is drawn open so both read.
        openm = a == "dueling"
        ax.scatter(r["E"], r["throughput"], s=58 if openm else 50,
                   facecolor="none" if openm else ALGO_C[a],
                   edgecolor=ALGO_C[a] if openm else "white",
                   linewidth=1.7 if openm else 0.7,
                   marker=ALGO_M[a], zorder=6 if openm else 5, label=NM[a])
    ax.annotate("Dueling+CQL and DQN+CQL\ncoincide ($145.5$ vs $146.4$ J)",
                xy=(152, 19.9), xytext=(300, 16.6), fontsize=5.8,
                color=OK["grey"], ha="left",
                arrowprops=dict(arrowstyle="-", color=OK["grey"], lw=0.7))
    hx, hy = 166.5, 19.22
    ax.add_patch(plt.Rectangle((0, hy), hx, 30 - hy, facecolor=OK["blue"],
                               alpha=0.07, zorder=0))
    ax.annotate("everything in this box uses less energy\nAND carries more traffic than the\ntuned controller",
                xy=(92, 24.9), fontsize=5.8, color=OK["blue"], ha="left", va="top")
    ax.annotate("", xy=(205, 22.4), xytext=(265, 20.4),
                arrowprops=dict(arrowstyle="->", color=OK["grey"], lw=0.9))
    ax.text(268, 20.2, "better", fontsize=6.3, style="italic", color=OK["grey"])
    ax.set_xlabel("station energy over the window (J)")
    ax.set_ylabel("aggregate throughput (Mb/s)")
    ax.set_xlim(80, 520); ax.set_ylim(12.2, 26.4)
    ax.grid(color="#E8E8E8", lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.2, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.20), handletextpad=0.2,
              columnspacing=1.0, borderpad=0.2)
    save(fig, out, "fig_pareto")


# ---------------------------------------------------------------- fig_perfit
def fig_perfit(tdir, out):
    mat, H = rows(tdir, "table2_matched")
    fig, ax = plt.subplots(figsize=(DCOL * 0.52, 2.5))
    rng = np.random.default_rng(0)
    for y, a in enumerate(ORDER):
        v = np.array(sorted(mat[a]["fit_means"].values()))
        ax.scatter(v, y + rng.uniform(-0.17, 0.17, len(v)), s=18,
                   color=ALGO_C[a], marker=ALGO_M[a], alpha=0.85, zorder=3,
                   edgecolor="white", linewidth=0.4)
        ax.plot([v.mean()] * 2, [y - 0.32, y + 0.32], color=OK["grey"],
                lw=1.6, zorder=4)
    ax.axvline(H, color=OK["grey"], ls="--", lw=1.1, zorder=2)
    ax.axvspan(152.98, 193.54, color=OK["grey"], alpha=0.07, zorder=0)
    ax.annotate("no fit of any method\nlands in this 40.6 J gap",
                xy=(173, -0.95), fontsize=5.8, color=OK["grey"], ha="center",
                va="center", bbox=dict(facecolor="white", edgecolor="none",
                                        alpha=0.92, pad=1.5))
    ax.text(H - 2.5, 4.75, "hand-designed", fontsize=6.2, color=OK["grey"],
            ha="right")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NM[a] for a in ORDER]); ax.invert_yaxis()
    # Just the quantity and its unit. The trailing "-- one point per trained
    # fit" was 0.38 pt wider than the page tight-bbox gave it, so "fit" was
    # clipped off the published PDF and the label read "...per trained". The
    # caption already says "one point per training seed, ten per method", so
    # the clause was redundant with the one place a reader actually looks.
    ax.set_xlabel("station energy over the window (J)")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5); ax.set_axisbelow(True)
    ax.margins(y=0.30)
    save(fig, out, "fig_perfit")


# -------------------------------------------------------------- fig_ablation
def fig_ablation(tdir, out):
    mat, H = rows(tdir, "table2_matched")
    pre = {q: rows(tdir, f"table_preset_{q}")[0]
           for q in ("throughput", "balanced", "energy")}
    rw = [("Eq. (2)", {a: mat[a] for a in mat}, OK["blue"]),
          (r"inh. $w_{net}$=0.25", pre["throughput"], OK["green"]),
          (r"inh. $w_{net}$=0.35", pre["balanced"], OK["orange"]),
          (r"inh. $w_{net}$=0.60", pre["energy"], OK["red"])]
    # (label, json key, reference line, note, where to put the reference label)
    panels = [("energy (J)", "E", H, "lower is better", (-0.45, "left", "bottom")),
              ("throughput (Mb/s)", "throughput", 19.22, "higher is better",
               (len(ORDER) - 0.55, "right", "bottom")),
              ("decisions over 3 s backlog", "over3s", 0.41, "lower is better",
               (-0.45, "left", "bottom")),
              ("OFDMA share", "ofdma", 0.0, None, None)]
    # Single column by default. These two panels used to be drawn at DCOL and
    # placed in a figure*, which cost about a page of a 9-page budget. Dropping
    # the float to one column WITHOUT redrawing would have scaled the PDF by
    # 0.49 and rendered every 8 pt label at 3.9 pt, so the geometry changes
    # here instead and the type stays the size it was.
    fig, axes = plt.subplots(2, 2, figsize=(DCOL, 3.6) if WIDE else (COL, 3.85))
    w = 0.2
    for ax, (lab, key, ref, note, lpos) in zip(axes.ravel(), panels):
        x = np.arange(len(ORDER))
        for i, (rn, src, c) in enumerate(rw):
            ax.bar(x + (i - 1.5) * w, [src[a][key] for a in ORDER], w,
                   color=c, label=rn if ax is axes[0, 0] else None,
                   edgecolor="white", linewidth=0.5, zorder=3)
        if ref:
            ax.axhline(ref, color=OK["grey"], ls="--", lw=1.0, zorder=4)
            if WIDE:
                lx, lha, lva = lpos
                ax.annotate("hand-designed", (lx, ref), fontsize=5.5,
                            color=OK["grey"], ha=lha, va=lva)
            # At COL the word is about two bar groups wide, and in the
            # energy panel every patch of axis next to the line already has
            # a bar in it, so the label would have to sit on top of the
            # data. The line goes in the legend instead and is annotated
            # nowhere.
        ax.set_xticks(x)
        if WIDE:
            ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=6,
                               linespacing=0.9)
        else:
            ax.set_xticklabels([SHORT_COL[a] for a in ORDER], fontsize=6,
                               rotation=35, ha="right",
                               rotation_mode="anchor")
        ax.set_ylabel(lab, fontsize=7)
        if note:
            ax.set_title(note, fontsize=6, color=OK["grey"], loc="right")
        ax.grid(axis="y", color="#E8E8E8", lw=0.5); ax.set_axisbelow(True)
    if WIDE:
        axes[0, 0].legend(frameon=False, fontsize=6.2, ncol=4,
                          loc="upper center", bbox_to_anchor=(1.05, 1.38),
                          columnspacing=1.2, handletextpad=0.4)
    else:
        h, l = axes[0, 0].get_legend_handles_labels()
        h.append(Line2D([], [], color=OK["grey"], ls="--", lw=1.0))
        l.append("hand-designed")
        axes[0, 0].legend(h, l, frameon=False, fontsize=6.2, ncol=3,
                          loc="upper center", bbox_to_anchor=(1.10, 1.52),
                          columnspacing=1.0, handletextpad=0.4)
    if WIDE:
        fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.105,
                            wspace=0.26, hspace=0.46)
        save(fig, out, "fig_ablation", tight=False)
    else:
        # 0.075 of 3.5 in is 0.26 in, which is narrower than the y tick
        # labels plus the axis label, so both left panels lost their
        # ylabel entirely. Let the layout engine measure it instead of
        # carrying a second set of hand-tuned margins.
        fig.subplots_adjust(top=0.865, bottom=0.06, wspace=0.40, hspace=0.46)
        save(fig, out, "fig_ablation")


# -------------------------------------------------------------- fig_training
def fig_training(cdir, out):
    # Side by side at DCOL, stacked at COL: two panels squeezed into half a
    # column each would leave the epoch axis unreadable.
    # Three panels, because a reader asking whether this overfits needs the
    # training split and the held-out split on the same epoch axis. Panel 0 is
    # the only quantity measured on the TRAINING split; panels 1 and 2 are both
    # measured on the held-out episodes. Training loss is normalised by each
    # run's own first epoch, since five objectives on five scales share one
    # axis and only the SHAPE is being compared.
    if WIDE:
        fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.5))
    else:
        # One shared epoch axis. Three separate ones would spend about
        # 44 pt of a nine-page budget repeating the same ticks twice.
        fig, axes = plt.subplots(3, 1, figsize=(COL, 3.95), sharex=True)
    for a in ORDER:
        fs = sorted(glob.glob(os.path.join(cdir, f"model_ms*_{a}_curve.npz")))
        if not fs:
            continue
        tl = np.vstack([np.load(f, allow_pickle=True)["loss"] for f in fs])
        tl = tl / tl[:, [0]]
        vr = np.vstack([np.load(f, allow_pickle=True)["val_reward_mean"] for f in fs])
        vq = np.vstack([np.load(f, allow_pickle=True)["val_q_mean"] for f in fs])
        ep = np.load(fs[0], allow_pickle=True)["epoch"]
        for ax, M, lab in ((axes[0], tl, "training loss\n(/ its epoch 1)"),
                           (axes[1], vr, "held-out reward"),
                           (axes[2], vq, r"FQE value $\hat V$")):
            m, s = M.mean(0), M.std(0)
            ax.plot(ep, m, color=ALGO_C[a], lw=1.3, label=NM[a], zorder=3)
            ax.fill_between(ep, m - s, m + s, color=ALGO_C[a], alpha=0.14,
                            linewidth=0, zorder=2)
            ax.set_ylabel(lab, fontsize=6.6)
            ax.grid(color="#E8E8E8", lw=0.5); ax.set_axisbelow(True)
    axes[-1].set_xlabel("epoch")
    axes[0].set_yscale("log")
    axes[0].set_title("training split", fontsize=6.2, color=OK["grey"], loc="right")
    axes[1].set_title("held-out split", fontsize=6.2, color=OK["grey"], loc="right")
    axes[1].annotate("mean $\\pm$ 1 s.d. over the 10 training seeds",
                     xy=(0.97, 0.04), xycoords="axes fraction", fontsize=6,
                     color=OK["grey"], ha="right")
    if WIDE:
        axes[2].annotate("DDQN's value estimate saturates at the\n$\\pm 50$ target clip: the divergence that\nexplains its rank in Table II",
                         xy=(55, 49), xytext=(78, 36), fontsize=6, color=OK["red"],
                         arrowprops=dict(arrowstyle="->", color=OK["red"], lw=0.8))
    else:
        # Shorter, and placed BELOW the saturated curve rather than to its
        # right, where one column leaves no room. The caption carries the
        # rest of the sentence.
        axes[2].annotate("saturates at the $\\pm 50$ clip",
                         xy=(60, 49), xytext=(84, 30), fontsize=6,
                         color=OK["red"], ha="center",
                         arrowprops=dict(arrowstyle="->", color=OK["red"], lw=0.8))
    # Below the shared x label, not on top of it.
    axes[2].legend(frameon=False, fontsize=6.4, ncol=2, loc="upper center",
                   bbox_to_anchor=(0.5, -0.42), columnspacing=1.4)
    axes[1].annotate("DDQN collapses at epoch ~40", xy=(42, -0.3), xytext=(60, 0.08),
                     fontsize=6, color=OK["red"],
                     arrowprops=dict(arrowstyle="->", color=OK["red"], lw=0.8))
    fig.tight_layout()
    save(fig, out, "fig_training")


if __name__ == "__main__":
    tdir = sys.argv[1] if len(sys.argv) > 1 else "results/tables"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures/new"
    cdir = sys.argv[3] if len(sys.argv) > 3 else "data/training-curves"
    fig_pareto(tdir, out)
    fig_perfit(tdir, out)
    fig_ablation(tdir, out)
    fig_training(cdir, out)

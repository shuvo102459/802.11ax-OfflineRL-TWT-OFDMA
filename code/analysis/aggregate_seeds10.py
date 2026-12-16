#!/usr/bin/env python3
"""
aggregate_seeds10.py -- build Table II's learned block from a seeds10 result tree.

Reproduces exactly the five statistics the published table reports per algorithm:

  E (J)          mean over the 50 paired eval seeds of the PER-SEED MEAN ACROSS
                 THE TEN FITS, +/- the sd across the ten fit means
  throughput     Mb/s, same mean-over-runs basis
  backlog (ms)   queue bytes over offered rate, a drain-time proxy, NOT latency
  >3 s           fraction of decisions whose backlog proxy exceeds 3 s
  OFDMA          share of decisions with the scheduler enabled
  d vs hand      (mean over runs - hand) / hand, hand = heur2/eval_free
  p              Wilcoxon signed-rank, the 50 paired per-seed values vs hand
  oracle d       the single lowest-energy fit, scored on the same seeds
                 (retrospective by construction, reported as such)

VALIDATE IT BEFORE YOU TRUST IT. Run with --expect-published against v2's
published `seeds10` tree; it must reproduce the printed table
(IQL 107.3 +/- 2.6, -35.6 %, oracle -37.2 %, ...). A tool that cannot reproduce
a known answer is not evidence about a new one.

The result json does NOT record sp_aligned / sleep_guard_us -- evaluate.py never
wrote them (code/evaluate.py:284). That omission is why the original Table II
mixed two simulator configurations without anyone noticing, so this script will
not infer the configuration: pass --config-note and it is copied into the output
verbatim, and the matched run additionally ships a PROVENANCE.txt.

Usage:
  aggregate_seeds10.py --root <results/final/seeds10_matched> \\
      --hand <v2/results/final/heur2/eval_free> [--json out.json] [--tex out.tex]
  aggregate_seeds10.py --expect-published --root <v2/results/final/seeds10> --hand ...
"""
import argparse, glob, json, os, re, sys
import numpy as np

ALGOS = ["iql", "dqn", "dueling", "ddqn", "bc"]
LABEL = {"iql": "IQL", "dqn": "DQN$+$CQL", "dueling": "Dueling$+$CQL",
         "ddqn": "DDQN", "bc": "BC"}
# The published table, for --expect-published. (E, sd, d_hand_%, oracle_%)
PUBLISHED = {"iql": (107.3, 2.6, -35.6, -37.2), "dqn": (193.0, 10.1, 15.9, 1.6),
             "dueling": (194.1, 14.7, 16.6, 0.7), "ddqn": (222.7, 13.5, 33.8, 23.7),
             "bc": (255.1, 12.4, 53.2, 42.7)}


def backlog_ms(d):
    """The table's backlog column. Prefer a recorded proxy; else derive it."""
    for k in ("backlog_ms", "backlog_ms_mean", "queue_drain_ms"):
        if k in d:
            return float(d[k])
    return float(d.get("delay_ms_mean", np.nan))


def over3s(d):
    for k in ("backlog_over_3s_frac", "over_3s_frac"):
        if k in d:
            return float(d[k])
    return float(d.get("delay_budget_viol_frac", np.nan))


def load_tree(root):
    """{algo: {fit_tag: {eval_seed: record}}} from <root>/<tag>/*.json."""
    out = {}
    for fp in glob.glob(os.path.join(root, "*", "*.json")):
        tag = os.path.basename(os.path.dirname(fp))          # e.g. s42_iql
        m = re.match(r"s(\d+)_(\w+)$", tag)
        if not m:
            continue
        fit, algo = m.group(1), m.group(2)
        if algo not in ALGOS:
            continue
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        if "energy_mj_total" not in d or "seed" not in d:
            continue
        out.setdefault(algo, {}).setdefault(fit, {})[int(d["seed"])] = d
    return out


def hand_by_seed(hand_dir):
    h = {}
    for fp in glob.glob(os.path.join(hand_dir, "*.json")):
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        if "energy_mj_total" in d and "seed" in d:
            h[int(d["seed"])] = d["energy_mj_total"] / 1000.0
    return h


def summarize(tree, hand, strict):
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    rows = []
    for algo in ALGOS:
        fits = tree.get(algo, {})
        if not fits:
            continue
        # seeds every fit has -- paired analysis must use the same seed set
        common = set.intersection(*[set(v) for v in fits.values()]) if fits else set()
        common &= set(hand)
        if strict and len(common) < 50:
            print(f"  !! {algo}: only {len(common)} seeds common to all "
                  f"{len(fits)} fits and the hand arm; expected 50", file=sys.stderr)
        seeds = sorted(common)
        if not seeds:
            continue
        # per fit: its mean E over the common seeds (the +/- is the sd of these)
        fit_means = {f: np.mean([fits[f][s]["energy_mj_total"] / 1000.0 for s in seeds])
                     for f in fits}
        # per seed: mean across fits (the paired series the test uses)
        per_seed = np.array([np.mean([fits[f][s]["energy_mj_total"] / 1000.0
                                      for f in fits]) for s in seeds])
        hand_v = np.array([hand[s] for s in seeds])

        def col(key, fn=None):
            vals = [np.mean([(fn(fits[f][s]) if fn else fits[f][s].get(key, np.nan))
                             for f in fits]) for s in seeds]
            return float(np.nanmean(vals))

        E = float(per_seed.mean())
        sd = float(np.std(list(fit_means.values()), ddof=1)) if len(fit_means) > 1 else 0.0
        d_hand = 100.0 * (E - hand_v.mean()) / hand_v.mean()
        best = min(fit_means, key=lambda f: fit_means[f])
        oracle = 100.0 * (fit_means[best] - hand_v.mean()) / hand_v.mean()
        p = None
        if wilcoxon is not None and len(seeds) > 5:
            try:
                p = float(wilcoxon(per_seed, hand_v).pvalue)
            except Exception:
                p = None
        rows.append(dict(algo=algo, label=LABEL[algo], n_fits=len(fits),
                         n_seeds=len(seeds), E=E, sd=sd,
                         throughput=col("throughput_mbps"),
                         backlog_ms=col(None, backlog_ms),
                         over3s=col(None, over3s),
                         ofdma=col("ofdma_on_share"),
                         d_hand_pct=d_hand, p=p,
                         oracle_pct=oracle, oracle_fit=best,
                         fit_means={k: float(v) for k, v in fit_means.items()}))
    rows.sort(key=lambda r: r["E"])
    return rows


def fmt_p(p):
    if p is None:
        return "--"
    for e in range(2, 18):
        if p < 10.0 ** -e <= 1:
            continue
        return f"$<\\!10^{{-{e-1}}}$" if e > 2 else f"${p:.3f}$"
    return "$<\\!10^{-16}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--hand", required=True)
    ap.add_argument("--json")
    ap.add_argument("--tex")
    ap.add_argument("--config-note", default="")
    ap.add_argument("--expect-published", action="store_true",
                    help="assert the published Table II numbers are reproduced")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()

    tree = load_tree(a.root)
    hand = hand_by_seed(a.hand)
    if not tree:
        sys.exit(f"no usable results under {a.root}")
    if not hand:
        sys.exit(f"no hand-designed reference under {a.hand}")
    total = sum(len(s) for f in tree.values() for s in f.values())
    print(f"loaded {total} evaluations: "
          + ", ".join(f"{k}={sum(len(s) for s in v.values())}" for k, v in sorted(tree.items()))
          + f"   hand reference n={len(hand)} mean={np.mean(list(hand.values())):.1f} J")
    if total < 2500 and not (a.allow_partial or a.expect_published):
        sys.exit(f"only {total}/2500 evaluations present; pass --allow-partial "
                 f"to aggregate an unfinished run")

    rows = summarize(tree, hand, strict=not a.allow_partial)

    print(f"\n{'arm':16s} {'fits':>4s} {'seeds':>5s} {'E (J)':>16s} {'tput':>7s} "
          f"{'backlog':>8s} {'>3s':>6s} {'OFDMA':>7s} {'d hand':>8s} {'oracle':>8s}")
    for r in rows:
        print(f"{r['label'].replace('$+$','+'):16s} {r['n_fits']:4d} {r['n_seeds']:5d} "
              f"{r['E']:9.1f} +/-{r['sd']:5.1f} {r['throughput']:7.2f} "
              f"{r['backlog_ms']:8.0f} {r['over3s']:6.2f} {100*r['ofdma']:6.0f}% "
              f"{r['d_hand_pct']:+7.1f}% {r['oracle_pct']:+7.1f}%")

    if a.expect_published:
        print("\nvalidation against the published Table II:")
        bad = 0
        for r in rows:
            e, sd, dh, orc = PUBLISHED[r["algo"]]
            chk = [("E", r["E"], e, 0.15), ("sd", r["sd"], sd, 0.6),
                   ("d_hand", r["d_hand_pct"], dh, 0.6), ("oracle", r["oracle_pct"], orc, 0.6)]
            for nm, got, exp, tol in chk:
                ok = abs(got - exp) <= tol
                bad += not ok
                print(f"  {'ok  ' if ok else 'FAIL'} {r['algo']:8s} {nm:7s} "
                      f"got {got:8.2f}  published {exp:8.2f}  tol {tol}")
        print(f"\n{'ALL MATCH -- the aggregator is trustworthy' if not bad else f'{bad} MISMATCH(ES)'}")
        if bad:
            sys.exit(1)

    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)) or ".", exist_ok=True)
        json.dump(dict(root=os.path.abspath(a.root), hand=os.path.abspath(a.hand),
                       n_evaluations=total, config_note=a.config_note,
                       hand_mean_J=float(np.mean(list(hand.values()))), rows=rows),
                  open(a.json, "w"), indent=1)
        print(f"\nwrote {a.json}")

    if a.tex:
        with open(a.tex, "w") as f:
            f.write("% generated by code/aggregate_seeds10.py -- do not hand-edit\n")
            if a.config_note:
                f.write(f"% config: {a.config_note}\n")
            f.write("\\multicolumn{9}{l}{\\emph{offline RL, 10 training seeds each}} \\\\\n")
            for r in rows:
                f.write(f"\\quad {r['label']} & ${r['E']:.1f} \\pm {r['sd']:.1f}$ & "
                        f"${r['throughput']:.2f}$ & ${r['backlog_ms']:.0f}$ & "
                        f"${r['over3s']:.2f}$ & ${100*r['ofdma']:.0f}\\,\\%$ & "
                        f"${r['d_hand_pct']:+.1f}\\,\\%$ & {fmt_p(r['p'])} & "
                        f"${r['oracle_pct']:+.1f}\\,\\%$ \\\\\n")
        print(f"wrote {a.tex}")


if __name__ == "__main__":
    main()

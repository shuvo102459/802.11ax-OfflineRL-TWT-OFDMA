#!/usr/bin/env python3
"""
Bake each published reward preset into its own dataset.

WHY NOT JUST PASS --preset
--------------------------
`train_offline.py` recombines a reward from preset weights when r_sum /
r_fairness / r_network are present, but **`fqe.py` has no --preset flag**: it
reads `d["rewards"]` directly (fqe.py:213 and :229). `matched_stat_balanced.npz`
stores the BALANCED recombination in `rewards`, so training with
`--preset energy` would have trained on the energy reward while FQE ranked that
run's checkpoints by the balanced reward -- silently, and wrongly for two of the
three presets. Checkpoint selection would then optimise a different objective
from training.

So the reward is baked in here instead, and the components are stored under
r_*_orig so `train_offline.py` falls through to the stored scalar (the same
trick build_energy_v2.py uses). Training and FQE then read the identical
reward, and the --preset flag is inert and cannot matter.

The preset reward is a plain linear combination of the three components, so
unlike energy-v2 there is no z-scoring and therefore no train/holdout fit-apply
asymmetry to get wrong.

CAVEAT, measured and deliberately preserved: all three presets are nearly
uncorrelated with station energy -- corr(reward, E) = -0.018 (balanced),
+0.024 (energy), -0.051 (throughput), against -0.418 for energy-v2 -- because
R_network's energy term -0.20*tanh(total_energy/400) saturates: total energy
spans 1343-13459 mJ here, so the term spans 0.997573-1.000000 with sd 4.6e-5.
That is the published definition and is reproduced faithfully, not fixed.
"""
import os, sys
import numpy as np

PRESETS = {                       # (w_sum, w_fairness, w_network)
    "balanced":   (0.40, 0.25, 0.35),
    "energy":     (0.25, 0.15, 0.60),
    "throughput": (0.55, 0.20, 0.25),
}
GAMMA = 0.95
CLIP = 50.0

CARRY = ("states", "actions", "next_states", "dones", "episode_ids",
         "spawn_ids", "energy_mj", "delay_violation")


def build(src, dst, name, w):
    d = np.load(src, allow_pickle=True)
    for k in ("r_sum", "r_fairness", "r_network"):
        if k not in d.files:
            sys.exit(f"FATAL: {src} has no {k}; wrong source dataset")
    ws, wf, wn = w
    r = (ws * d["r_sum"].astype(np.float64)
         + wf * d["r_fairness"].astype(np.float64)
         + wn * d["r_network"].astype(np.float64))

    out = {k: d[k] for k in CARRY if k in d.files}
    out["rewards"] = r
    out["r_sum_orig"] = d["r_sum"]
    out["r_fairness_orig"] = d["r_fairness"]
    out["r_network_orig"] = d["r_network"]
    out["reward_kind"] = np.array(f"preset_{name}")
    out["preset_weights"] = np.array(w, dtype=np.float64)

    # gate: the discounted return must fit the trainer's Bellman target clip
    eid = d["episode_ids"]
    worst = 0.0
    for e in np.unique(eid):
        rr = r[eid == e]
        g = abs(float(np.sum(rr * GAMMA ** np.arange(len(rr)))))
        worst = max(worst, g)

    np.savez_compressed(dst, **out)
    status = "OK" if worst < CLIP else "** EXCEEDS CLIP **"
    print(f"  {name:11s} {os.path.basename(dst):42s} n={len(r):6d} "
          f"r={r.mean():+.4f}+-{r.std():.4f}  max|G|={worst:5.2f}  {status}")
    if worst >= CLIP:
        sys.exit(f"FATAL: {name} discounted return {worst:.2f} exceeds the "
                 f"+-{CLIP:.0f} target clip; training would be biased")
    return r


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_tr = os.path.join(here, "data", "matched_stat_balanced.npz")
    src_ho = os.path.join(here, "data", "matched_stat_balanced_holdout.npz")
    outdir = os.path.join(here, "data", "presets")
    os.makedirs(outdir, exist_ok=True)

    for name, w in PRESETS.items():
        print(f"preset {name} weights {w}")
        rt = build(src_tr, os.path.join(outdir, f"preset_{name}.npz"), name, w)
        build(src_ho, os.path.join(outdir, f"preset_{name}_holdout.npz"), name, w)

        # report the energy blindness explicitly so it is never a surprise later
        d = np.load(src_tr)
        E = d["states"][:, 2 + np.arange(16) * 8 + 7].sum(axis=1)
        print(f"              corr(reward, station energy) = "
              f"{np.corrcoef(rt, E)[0, 1]:+.4f}   (energy-v2 achieves -0.4182)")
    print("\nall presets built")


if __name__ == "__main__":
    main()

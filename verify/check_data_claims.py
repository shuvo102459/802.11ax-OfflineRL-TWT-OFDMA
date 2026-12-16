#!/usr/bin/env python3
"""
check_data_claims.py -- verify the claims about the DATA, the way check_claims.py
verifies the claims about the PDF.

It exists because of a trap found in the 2026-11-15 audit: the Eq. (1) datasets
(`matched_stat_e2*.npz`) carry no energy column, so the saturation and
correlation claims cannot be checked from them directly. The preset datasets do
carry `energy_mj`, and they are row-identical to the Eq. (1) ones -- this script
PROVES that alignment first, then uses the preset energy column for both.

Two further things it pins, each of which was got wrong once:

  * `energy_mj` is PER STATION. R_network sums over the 16 stations before
    applying tanh(.../400), so the saturation claim is about 16x this column.
    Checking tanh on the raw column gives 0.21-0.97 and looks like no saturation
    at all.
  * correlation is scale-invariant, so a x16 error cannot explain a changed
    correlation -- if the number moves, the DATA moved.

Usage: check_data_claims.py [data/datasets dir]
"""
import sys, os
import numpy as np

N_STA = 16          # scenario4: 16 stations; energy_mj is the per-station mean
SCALE = 400.0       # SCALES["total_energy"] in RL-room/reward_functions.py

CLAIMS = {
    "summed energy range (mJ)":      (1343, 13459, 2.0),
    "tanh(E_total/400) minimum":     (0.997573, None, 1e-5),
    "corr Eq.(1) reward vs energy":  (-0.338, None, 5e-3),
    "corr inherited balanced":       (-0.033, None, 5e-3),
    "corr inherited energy":         (-0.007, None, 5e-3),
    "corr inherited throughput":     (-0.059, None, 5e-3),
}


def load(d, n):
    return (np.load(os.path.join(d, f"{n}.npz"), allow_pickle=True),
            np.load(os.path.join(d, f"{n}_holdout.npz"), allow_pickle=True))


def main(d="data/datasets"):
    npass = nfail = 0

    def chk(label, got, want, tol):
        nonlocal npass, nfail
        ok = abs(got - want) <= tol
        npass += ok; nfail += not ok
        print(f"{'PASS' if ok else '**FAIL**':9s} {label:34s} {got:>12.6f}  expected {want}")

    e2, e2h = load(d, "matched_stat_e2")
    pb, pbh = load(d, "preset_balanced")

    print("row alignment (required before the energy column may be borrowed):")
    aligned = True
    for k in ("states", "actions", "episode_ids"):
        same = np.array_equal(e2[k], pb[k]) and np.array_equal(e2h[k], pbh[k])
        aligned &= same
        npass += same; nfail += not same
        print(f"{'PASS' if same else '**FAIL**':9s} {k} identical between Eq.(1) and preset npz")
    if not aligned:
        sys.exit("alignment failed -- the energy column may NOT be borrowed")
    print()

    E = np.concatenate([pb["energy_mj"], pbh["energy_mj"]]).astype(float) * N_STA
    r_e2 = np.concatenate([e2["rewards"], e2h["rewards"]])
    chk("summed energy min (mJ)", E.min(), 1343, 2.0)
    chk("summed energy max (mJ)", E.max(), 13459, 2.0)
    s = np.tanh(E / SCALE)
    chk("tanh(E/400) minimum", s.min(), 0.997573, 1e-5)
    chk("tanh(E/400) maximum", s.max(), 1.000000, 1e-6)
    chk("tanh(E/400) sd", s.std(), 4.6e-05, 2e-6)
    print()
    chk("corr Eq.(1) reward vs E", float(np.corrcoef(r_e2, E)[0, 1]), -0.338, 5e-3)
    for q, want in (("balanced", -0.033), ("energy", -0.007), ("throughput", -0.059)):
        a, b = load(d, f"preset_{q}")
        r = np.concatenate([a["rewards"], b["rewards"]])
        chk(f"corr inherited {q}", float(np.corrcoef(r, E)[0, 1]), want, 5e-3)
    print(f"\n{npass} passed, {nfail} failed")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/datasets")

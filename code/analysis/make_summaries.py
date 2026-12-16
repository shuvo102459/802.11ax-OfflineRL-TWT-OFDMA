#!/usr/bin/env python3
"""
make_summaries.py -- flatten the shipped result json into two CSVs that state
the two findings directly, so neither has to be re-derived by hand.

config_vs_data.csv : published -> corrected setting -> + matched data, per
                     method, with each change's share of the total move.
reward_ablation.csv: the same methods under four rewards, ordered by weight on
                     the inherited family's saturated network term.

Usage: make_summaries.py <results/tables dir> <results/summary dir>
"""
import csv, json, os, sys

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

def rows(p):
    d = json.load(open(p))
    return {r["algo"]: r for r in d["rows"]}, d["hand_mean_J"]


def main(tdir, odir):
    os.makedirs(odir, exist_ok=True)
    iso, hand = rows(os.path.join(tdir, "table2_published_reeval.json"))
    mat, _ = rows(os.path.join(tdir, "table2_matched.json"))

    p1 = os.path.join(odir, "config_vs_data.csv")
    with open(p1, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "published_J", "corrected_setting_J", "plus_matched_data_J",
                    "setting_dJ", "data_dJ", "total_dJ", "setting_share_pct",
                    "beats_hand_published", "beats_hand_setting", "beats_hand_final",
                    "ofdma_share_published", "ofdma_share_setting", "ofdma_share_final"])
        PUB = published(tdir)
        # the published OFDMA shares are transcribed (their runs predate this
        # release); the final ones are READ from the json rather than retyped.
        pub_share = {"iql": .00, "dqn": .23, "dueling": .25, "ddqn": .43, "bc": .48}
        for a in ORDER:
            p, i, m = PUB[a], iso[a]["E"], mat[a]["E"]
            tot = p - m
            setting, data = p - i, i - m
            # A "share of the total" is only meaningful when both components push
            # the same way. For BC and DDQN the data pushes BACK against the
            # setting, so the total is a small difference of two large opposed
            # numbers and the ratio explodes (2309 % for DDQN). Report the two
            # magnitudes instead and say why.
            share = (f"{100*setting/tot:.1f}" if setting * data > 0 and abs(tot) > 1e-9
                     else "n/a (effects oppose)")
            w.writerow([NAMES[a], f"{p:.1f}", f"{i:.1f}", f"{m:.1f}",
                        f"{setting:+.1f}", f"{data:+.1f}", f"{tot:+.1f}", share,
                        p < hand, i < hand, m < hand,
                        f"{pub_share[a]:.2f}", f"{iso[a]['ofdma']:.4f}",
                        f"{mat[a]['ofdma']:.4f}"])

    pre = {q: rows(os.path.join(tdir, f"table_preset_{q}.json"))[0]
           for q in ("throughput", "balanced", "energy")}
    wnet = {"throughput": 0.25, "balanced": 0.35, "energy": 0.60}
    p2 = os.path.join(odir, "reward_ablation.csv")
    with open(p2, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "reward", "w_net", "E_J", "sd_J",
                    "delta_vs_hand_pct", "beats_hand", "throughput_mbps", "ofdma_share"])
        for a in ORDER:
            r = mat[a]
            w.writerow([NAMES[a], "eq1_energy_v2", "", f"{r['E']:.1f}", f"{r['sd']:.1f}",
                        f"{r['d_hand_pct']:+.1f}", r["E"] < hand,
                        f"{r['throughput']:.2f}", f"{r['ofdma']:.4f}"])
            for q in ("throughput", "balanced", "energy"):
                r = pre[q][a]
                w.writerow([NAMES[a], f"inherited_{q}", wnet[q], f"{r['E']:.1f}",
                            f"{r['sd']:.1f}", f"{r['d_hand_pct']:+.1f}", r["E"] < hand,
                            f"{r['throughput']:.2f}", f"{r['ofdma']:.4f}"])

    with open(os.path.join(odir, "hand_designed_reference.txt"), "w") as f:
        f.write(f"hand-designed controller, free choice of OFDMA mode: "
                f"{hand:.4f} J\n50 paired evaluation seeds (90000-90049).\n"
                f"Every delta in these CSVs is against this value.\n")
    print(f"wrote {p1}\nwrote {p2}\nwrote {odir}/hand_designed_reference.txt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/tables",
         sys.argv[2] if len(sys.argv) > 2 else "results/summary")

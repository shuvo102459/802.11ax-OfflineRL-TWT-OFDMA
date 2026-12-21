# Offline RL for joint TWT + uplink OFDMA scheduling — results release

**Assembled 2026-11-15, audited and corrected the same day — see `CORRECTIONS.md`.** Everything in this folder is a **copy**. Nothing in
`wifi6-twt-ofdma-v2/`, `wifi6-twt-ofdma-matched/`, `paper-bundle-20261102/` or
any earlier dataset was moved or modified to produce it.

Two compute campaigns finished since the last release, 154.9 h of unattended
simulation in total, and between them they changed what the paper claims:

| | what it ran | answer |
|---|---|---|
| **isolation run** | the *published* checkpoints re-evaluated under the corrected setting, training data untouched | the Table II crossover is the **evaluation setting** (92–95 %), not the matched data |
| **reward ablation** | all five methods × 10 seeds × 3 inherited reward weightings | **only Eq. (1)** puts three methods below the hand-designed controller |

Reference throughout: the hand-designed controller with free choice of OFDMA
mode, **166.49 J** over a 42-decision window, 50 paired seeds (90000–90049).

---

## The three results

### 1. Table II — the headline (`results/tables/table2_matched.*`)

| method | energy (J) | Δ vs hand-designed | OFDMA share |
|---|---|---|---|
| **IQL** | **103.8 ± 3.2** | **−37.7 %** | 0 % |
| Dueling+CQL | 145.5 ± 4.5 | −12.6 % | 6 % |
| DQN+CQL | 146.4 ± 3.7 | −12.1 % | 7 % |
| DDQN | 221.1 ± 16.8 | +32.8 % | 48 % |
| BC | 222.1 ± 8.1 | +33.4 % | 52 % |

Not an averaging artefact: **all 30 fits** behind the three winners come in below
166.5 J and **none of the 20** behind the two losers does, the groups separating
completely at 153.0 against 193.5 J.

**The saving is not throughput given away.** All three winners carry *more*
traffic than the controller's 19.22 Mb/s, so each strictly **Pareto-dominates**
it. Per carried bit, over the 42 × 2.048 s = 86.0 s window:

| arm | mJ per Mb | vs hand-designed |
|---|---|---|
| hand-designed | 100.7 | — |
| **IQL** | **57.1** | **−43.3 %** |
| Dueling+CQL | 84.3 | −16.3 % |
| DQN+CQL | 85.6 | −15.0 % |
| DDQN | 166.5 | +65.3 % |
| BC | 164.1 | +62.9 % |

On the normalised metric the TWT literature reports, IQL's margin is −43.3 %
rather than the −37.7 % on energy alone.

### 2. Which change caused the crossover (`table2_published_reeval.*`, `summary/config_vs_data.csv`)

| method | published | + corrected setting | + matched data | setting's share |
|---|---|---|---|---|
| IQL | 107.3 | 107.2 | 103.8 | 2 % |
| DQN+CQL | 193.0 | **148.6** | 146.4 | **95 %** |
| Dueling+CQL | 194.1 | **149.6** | 145.5 | **91 %** |
| BC | 255.1 | 176.6 | 222.1 | n/a — effects oppose |
| DDQN | 222.7 | 186.8 | 221.1 | n/a — effects oppose |

Both CQL variants **already beat the controller on the original logs** once every
arm is scored alike. The published figures (+15.9 %, +16.6 %) were an artefact of
our own harness: learned arms that set the OFDMA bit were scored with naive
trigger placement and an 8 ms sleep guard that the baselines never paid.

IQL moves 107.3 → 107.2 J, confirming the setting is inert for an arm that never
sets the bit — the consistency check that makes the rest credible.

The data's effect is **method-dependent in sign**: it costs DDQN 34.3 J and BC
45.5 J while helping the three winners, so it is not a rising tide. The share of
decisions setting the bit also moves with *no retraining at all* (23/25/48 % →
10/11/26 %), which is why a bound projected from an average energy rescale does
not predict a re-run — see the caveat section.

### 3. The reward is a second necessary condition (`table_preset_*.*`, `summary/reward_ablation.csv`)

Same data, same setting, **only the reward changed.** `w_net` is the weight on
the inherited family's network term.

| method | **Eq. (1)** | `w_net`=0.25 | `w_net`=0.35 | `w_net`=0.60 |
|---|---|---|---|---|
| IQL | **103.8** | 108.9 | 111.0 | 120.1 |
| DQN+CQL | **146.4** | 178.8 | 182.8 | 210.0 |
| Dueling+CQL | **145.5** | 180.3 | 185.7 | 207.2 |
| BC | 222.1 | 221.2 | 221.4 | 219.5 |
| DDQN | 221.1 | 227.6 | 229.1 | 230.0 |

- **Eq. (1) is best for every method that uses the reward**, monotone in `w_net`
  for four of five.
- **Under all three inherited weightings only IQL beats the controller — 1 of 5,
  against 3 of 5 under Eq. (1).** Three methods winning therefore requires the
  reward *and* the common setting. Two conditions, not one.
- Energy is ordered by weight on a term whose energy contribution **saturates**:
  `tanh(E/400)` spans 0.9976 to 1.0000 across the observed 1.3–13.5 J. The
  weighting labelled *energy* puts the most weight there and is the **worst on
  energy**; the one labelled *throughput* is the best. A weight's name does not
  make it measure that quantity.
- **BC is the internal control**: it ignores the reward and spans 2.6 J across
  all four. The one method the reward cannot reach is the one it does not move.

---

## Folder map

```
README.md                     this file
CORRECTIONS.md                five figures corrected in the 2026-11-15 audit, and where superseded copies survive
MANIFEST.sha256               checksum of every file here

paper/                        the manuscript, built and verified
  main.pdf                    9 pages, 0 errors, 0 overfull boxes
                              (SECON's limit is 9, and the build is anonymous:
                               flip \anonfalse in main.tex for camera-ready)
  main.tex, sections/, tables/, figures/, refs.bib

results/
  tables/                     the five result tables, json + LaTeX
    table2_matched.*            Table II (the headline)
    table2_published_reeval.*   the isolation run
    table_preset_{balanced,energy,throughput}.*
  summary/                    the two findings flattened to CSV
    config_vs_data.csv
    reward_ablation.csv
    hand_designed_reference.txt
  raw-evaluations/            every per-evaluation json, 12,550 of them
    seeds10_matched/            2,500   Table II
    hand_designed_free_choice/     50   the 166.49 J reference
    seeds10_published_reeval/   2,500   isolation
    presets10/                  7,500   reward ablation

figures/
  paper/                      the figures of the earlier, superseded build
  new/                        the six drawn for this one, all single column
    fig_pareto.*                energy against throughput, all fourteen arms
    fig_perfit.*                every trained fit, not a mean
    fig_decomposition.*         which change moved Table II. RETIRED from the
                                paper on 2026-12-15 for the SECON 9-page limit,
                                by the author's decision. It was not found
                                wrong. The result it draws still ships, in
                                results/tables/table2_published_reeval.* and
                                results/raw-evaluations/seeds10_published_reeval/,
                                and check_claims.py now asserts its text is
                                ABSENT from the paper rather than present, so
                                the figure and the prose cannot drift apart.
    fig_ablation.*              the reward ablation on four metrics
    fig_training.*              three panels on one shared epoch axis: training
                                loss (training split), held-out reward and FQE
                                value (held-out split). Redrawn 2026-12-15 to
                                show both splits, which the reviewers asked for.
                                The two Q curves are NOT a train/test pair:
                                train_offline.py's q_mean averages Q over all
                                760 actions, val_q_mean takes Q at the logged
                                action, so plotting them together would compare
                                two different estimators.
    fig_reward_ablation.*       the four rewards (not used by the paper)

data/
  datasets/                   the training data, reward baked in
    matched_stat_e2[_holdout].npz        Eq. (1)
    preset_{balanced,energy,throughput}[_holdout].npz

code/
  pipeline/                   the run scripts and the unattended stack
                              ARCHIVAL: these do not run from a clone. They
                              drive a sibling working tree, wifi6-twt-ofdma-v2/,
                              which is not part of this release, and they launch
                              ns-3. They are here as the record of how the runs
                              in results/ were actually produced, not as a step
                              you are expected to repeat. To rebuild the paper
                              from those results, use ./run_all.sh --paper-only.
    run_matched_seeds10.sh, run_published_reeval.sh, run_presets10.sh
    supervise_*.sh, ensure_all.sh, ensure_loop.sh, chain_*.sh, lib/
    UNATTENDED_RUNS.md          how the four layers work, and the two traps
  analysis/
    aggregate_seeds10.py        every table here came from this
    build_presets.py            bakes each reward into its own npz
    make_figures.py             fig_decomposition and fig_reward_ablation,
                                straight from results/tables
    make_results_figures.py     fig_pareto, fig_perfit, fig_ablation,
                                fig_training, same source. Both scripts draw
                                for ONE column by default, which is what the
                                paper places them at; FIGWIDE=1 gives the older
                                double-column geometry for slides or a poster.
    make_summaries.py           results/summary, same source

verify/
  check_claims.py             asserts what the rendered PDF does and does not say,
                              plus the 9-page limit, the double-blind strings,
                              every other tracked pdf and markdown file against
                              the retracted-claims list, and the manifest
  check_data_claims.py        asserts the saturation and correlation claims, from the npz
  check_camera_ready.sh       builds the NAMED version in a scratch directory
                              and asserts it also fits. check_claims.py reads
                              the anonymous build, so without this the named one
                              can reach ten pages unnoticed, which it did.
  make_manifest.sh            rewrites MANIFEST.sha256 over every tracked file.
                              Run it last, after the paper is rebuilt.
```

---

## Reproducing and verifying

```bash
PY=/home/shuvo/NS3-project/EHRL/bin/python3.11

# 1. the claim verifier against the built paper -> 0 failed, 9 pages.
#    It prints its own guard count; this file deliberately does not repeat it,
#    because a hand-typed count here went stale at 117 while the real one was 139.
$PY verify/check_claims.py paper/main.pdf

# 1b. the same, for the claims about the DATA   -> 12 passed, 0 failed
$PY verify/check_data_claims.py data/datasets

# 1c. the other build: \anonfalse, author block, same 9-page limit
./verify/check_camera_ready.sh

# 1d. after changing ANYTHING, refresh the checksums, then re-run step 1
./verify/make_manifest.sh

# 2. rebuild any table from its raw evaluations
$PY code/analysis/aggregate_seeds10.py \
      --root results/raw-evaluations/presets10/balanced \
      --hand results/raw-evaluations/hand_designed_free_choice \
      --json /tmp/t.json --tex /tmp/t.tex

# 3. regenerate the figures and CSVs from the tables
$PY code/analysis/make_figures.py   results/tables results/figures-check
$PY code/analysis/make_results_figures.py \
      results/tables results/figures-check data/training-curves
$PY code/analysis/make_summaries.py results/tables results/summary-check
```

`aggregate_seeds10.py` is the only tool that produced a number in this release,
and it is validated by `--expect-published`, which reproduces all 20 values of
the originally published Table II. A tool that cannot reproduce a known answer is
not evidence about a new one.

**Every guard in `check_claims.py` has been negative-tested.** The 20 guards
added for these two results fail against the pre-edit PDF and pass against the
current one, and the 4 guards that forbid the retracted text fail against a PDF
rebuilt specifically to contain it. The 9 guards added for SECON were tested the
same way: the page guard against an 18-page PDF, the 6 blind guards against the
camera-ready build with an `\anontrue` source beside it (5 fire; the sixth, the
one that forbids a first-person self-citation, fires against a PDF written to
contain the phrase), the stray-PDF sweep against `paper/paper.pdf`, a superseded
build that sat in this repository carrying 12 retracted strings while every
other check passed because every other check reads one file, and the markdown
sweep against a README with the superseded training-episode count put back. That last one
is tested in both directions, because it has to fire on a stale number stated as
fact and stay quiet on the same number quoted in the corrections section below,
which exists to record what the withdrawn claim was. This matters because an earlier guard in this
same file searched for a LaTeX-escaped string that `pdftotext` output can never
contain, and so passed vacuously for weeks.

The 14 guards added on 2026-12-16, for the claims the reviewer comments asked
for, were negative-tested together: one scratch build with all of them perturbed
at once, which fired 13 of the 14. The one that did not was labelled as a check
on the Fig. 6 caption, but its needle, `held-out split`, is also drawn into
`fig_training.pdf` as the middle panel's own axis title, so the figure satisfied
it while the caption said something else. It is now two guards, one for the
panel label and one for a phrase only the caption has, and each was failed
separately: the panel guard against a build with the figure swapped out, the
caption guard against a build with the phrase removed.

**`pdftotext` drops the hyphen when a compound breaks across a line.** A guard on
`instead of by advantage-weighted cloning` failed after an unrelated paragraph
was reflowed, because the PDF then rendered `advantage-weighted` across a line
break and the extracted text read `advantageweighted`. The claim had not
changed. Every match against PDF-extracted text is now also tried with hyphens
stripped from both sides, which rescues exactly that case and nothing else: a
reworded claim, a dropped word and a replaced sentence all still fail. The same
hyphen-blind view is applied to the ABSENT checks, where it makes them stricter,
since a retracted phrase broken across a line would otherwise have slipped past.

---

## Caveats that travel with these numbers

1. **The inherited rewards are nearly blind to station energy.** Correlation
   between reward and station energy is −0.033, −0.007 and −0.059 for the three
   weightings, against **−0.338** for Eq. (1) — 5.7× to 52× stronger. So
   `reward_ablation.csv` is a **justification for Eq. (1)**, not a reward-weight
   sensitivity analysis — a sweep over weights that cannot see energy measures
   the saturation, not the weighting.

2. **Every checkpoint filename says `balanced`, including under `energy/` and
   `throughput/`.** It is cosmetic: `train_offline.py`'s constructor default is
   `preset="balanced"` and the pipeline never passes `--preset`, because the
   reward is baked into the dataset. The ground truth is the `train_data` field
   *inside* each model — it correctly reads `preset_balanced.npz`,
   `preset_energy.npz`, `preset_throughput.npz` — and first-layer weights diverge
   56–85 % between presets. **Check `train_data`, never the filename.**

3. **A projected bound did not predict the re-run.** Before the isolation run we
   estimated the setting's share by applying its measured 15.4 % energy rescale
   at each policy's published OFDMA share, and concluded it covered "about a
   sixth" and would leave both CQL variants "near 186 J, above the baseline."
   Measured: 92–95 %, landing at 148.6/149.6 J, below it — wrong by 5.5×. The
   projection assumed the share was a property of the weights; it is a property
   of the trajectory the setting induces. That text has been removed from the
   paper and is now forbidden by `check_claims.py`.

4. **The Eq. (1) datasets carry no energy column.** `matched_stat_e2*.npz` has
   `states, actions, next_states, dones, episode_ids, rewards, r_*_orig` and no
   `energy_mj`, so the correlations above cannot be checked from them directly.
   The preset datasets do carry it and are **row-identical** — same `states`,
   `actions` and `episode_ids`, byte for byte — so the energy column may be
   borrowed. `verify/check_data_claims.py` proves that alignment first and then
   checks every data claim; it passes 12/12 on the shipped files.

   Two traps it also pins, each got wrong once during the audit: `energy_mj` is
   **per station**, and `R_network` sums over the 16 stations *before* applying
   `tanh(·/400)` — checking tanh on the raw column gives 0.21–0.97 and looks
   like no saturation at all. And correlation is scale-invariant, so a ×16 error
   can never explain a changed correlation; if that number moves, the data moved.

5. **What is not here.** The 32-station scalability arm, the margin sweep and the
   grouping sweep live in the earlier trees and are unchanged. The paper is 8
   pages against the 6-page limit stated in `main.tex`, which also still names a
   venue that has not been fixed.

---

## Run log

| phase | started | finished | wall-clock |
|---|---|---|---|
| isolation run | Nov 8 04:58 | Nov 9 01:29 | 20.5 h |
| presets, stage A (150 models) | Nov 9 01:31 | Nov 10 05:02 | 27.5 h |
| presets, stage B (FQE, 30 units) | Nov 10 05:02 | Nov 11 18:48 | 37.8 h |
| presets, stages C+D (7,500 evals) | Nov 11 18:48 | Nov 14 15:51 | 68.8 h |
| **total** | **Nov 8 04:58** | **Nov 14 15:51** | **154.9 h** |

Across all of it: **1 launch per run, 0 restarts, 0 stalls, 0 watchdog repairs,
0 human interventions.** `code/pipeline/UNATTENDED_RUNS.md` documents the four
layers and the two traps that make them work — an inherited `flock` held by an
orphaned `sleep`, and `pkill -f` matching the command line of the shell that
invoked it.

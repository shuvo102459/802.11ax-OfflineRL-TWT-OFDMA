# Offline RL for joint TWT and uplink OFDMA in IEEE 802.11ax

**Do Target Wake Time and Uplink OFDMA Combine? An Offline Reinforcement
Learning Study of Joint Scheduling in IEEE 802.11ax**

IEEE 802.11ax gave us two ways to save energy at a station. Target Wake Time
lets a station sleep between scheduled service periods, and uplink OFDMA lets
several stations share one transmission. In practice they are configured
separately and by hand. This work learns a single controller for both, from
logged data only, and measures the station energy it actually achieves.

The paper is [`paper/main.pdf`](paper/main.pdf), nine pages (the current SECON limit).

## What we found

We cast the joint problem as a 760-way action. At every decision the
controller picks a TWT schedule, a station-to-group assignment, and whether
uplink OFDMA is on. Five offline algorithms were trained on 101,052 logged
transitions in ns-3.44, then scored on 2,500 held-out evaluations.

| Method | Energy (J) | sd | Throughput (Mb/s) | OFDMA on | vs hand-designed |
|---|---|---|---|---|---|
| IQL | 103.8 | 3.2 | 21.13 | 0% | -37.7% |
| Dueling+CQL | 145.5 | 4.5 | 20.07 | 6% | -12.6% |
| DQN+CQL | 146.4 | 3.7 | 19.88 | 7% | -12.1% |
| DDQN | 221.1 | 16.8 | 15.44 | 48% | +32.8% |
| BC | 222.1 | 8.1 | 15.74 | 52% | +33.4% |
| *hand-designed* | *166.5* | | | | *reference* |

Three things come out of that table.

**IQL wins, and it wins consistently.** It reaches 103.8 J against the
tuned hand-designed controller's 166.5 J, a 37.7% reduction, and it does so
at higher throughput rather than by going quiet. The spread over ten training
runs is 3.2 J.

**Three of the five methods beat the hand-designed controller.** The two that do not
are exactly the two that leave uplink OFDMA enabled on about half their
decisions (48% and 52%).

**Enabling uplink OFDMA raised energy at every TWT configuration we tested.**
Both the learned policy and an independent coordinate search turn it off when
they are free to choose. That is the answer to the title question, and it is
not the answer we expected going in.

## Check the numbers yourself

Nothing here is typed by hand. Two gates recompute every claim from the
archived data and fail if anything disagrees.

```bash
python3 verify/check_claims.py       # every number printed in the paper
python3 verify/check_data_claims.py  # the dataset statistics behind them
```

The first reads the built PDF and runs 141 claim checks, including a list of
retracted phrasings that must *not* appear. The second recomputes the reward
statistics and correlations straight from the `.npz` datasets. Both need only
Python and NumPy, simulate nothing, and finish in seconds.

## What is in this repository

| Folder | What it holds |
|---|---|
| `paper/` | The LaTeX source, the sections, the tables, the figures, and the built PDF |
| `collect-scripts/` | Dataset collection, and the energy reward built from it |
| `offline-rl-scripts/` | Training all seeds, and selecting checkpoints by fitted-Q evaluation |
| `eval-scripts/` | The shared evaluator and every controlled comparison run through it |
| `analysis-scripts/` | Freezing results, generating the tables, drawing the figures |
| `code/` | The later campaigns: the matched re-collection, the preset sweep, the published re-evaluation |
| `verify/` | The two gates above |
| `results/` | The frozen summaries and the generated tables |
| `data/` | The four datasets and their holdout splits, plus the training curves |
| `figures/` | Every figure in vector and raster form |

## Rebuilding

To rebuild the paper from the frozen results:

```bash
./run_all.sh --paper-only
```

The original simulation pipeline is archived in a sibling working tree and is
not included in this release. `README-reproduce.md` explains this boundary and
points to the reproducible paper-only workflow. Re-running the ns-3 study requires
that archived source tree and its original environment.

## One thing worth reading first

`CORRECTIONS.md` records what changed after the first release and why. The
short version is that an evaluation-configuration fix, not the training data,
accounts for most of the difference between the earlier published table and
this one. We kept both tables in `results/tables/` so the two can be compared
directly.

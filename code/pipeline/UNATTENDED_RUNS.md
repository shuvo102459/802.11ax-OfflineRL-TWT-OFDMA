# Running the isolation + preset chain unattended

Two runs, in sequence, ~6 days total. Started 2026-11-08 05:00.

| phase | run | cost | what it answers |
|---|---|---|---|
| 1 | `run_published_reeval.sh` | ~22 h | Was the CQL crossover the matched **data** or the corrected **scoring**? |
| 2 | `run_presets10.sh` | ~122 h | All three reward presets, 5 algorithms x 10 seeds |

They must not overlap: both are ns-3-heavy and this box has four cores.

## Four layers

| layer | process | guarantees | restarted by |
|---|---|---|---|
| 1 | `run_published_reeval.sh` / `run_presets10.sh` | per-unit resumability (a policy with >=48 of its 50 json is skipped; stage A skips any model that *loads*) | its supervisor |
| 2 | `supervise_reeval.sh` / `supervise_presets10.sh` | restarts a pass that **exits** and one that **hangs** | `ensure_all.sh` |
| 3 | `chain_presets_after_reeval.sh` | sequences phase 2 after phase 1, waiting for simulators to drain | `ensure_all.sh` |
| 4 | `ensure_all.sh` (looped by `ensure_loop.sh`, and by the timer after a reboot) | covers the one thing nothing else covers: **a supervisor dying** | the systemd timer / cron |

## One command to make it healthy

```bash
./ensure_all.sh            # starts what is missing, leaves what is fine
./ensure_all.sh --status   # phase + every component up/down + simulator count
```

Idempotent, and verified so: run against a healthy stack it starts nothing and
writes no `ACTED` line. It picks its phase from the DONE markers, not from what
is running, so a reboot mid-run resumes the right one.

## Progress is a composite for the preset run

```
progress = models (stage A) + fqe rankings (stage B) + result json (stage D)
```

Stages A and B write rr markers; **stage C writes none, and stage D -- ~65 h,
more than half the run -- writes none either.** A marker-only watchdog would see
a frozen count for days and restart forever. Each term is monotonic.

`STALL_MIN=180` because the worst *legitimate* gap is a stage-B FQE batch: four
jobs behind a `wait` barrier with a 7200 s per-job cap, so ~2 h of no new
ranking is normal. Typical gaps are ~11 min (A), ~12 min (B), ~40 s (D).

## Two traps that cost real time here

**An orphaned `sleep` inherits the flock.** The lock lives on a file
*descriptor*, and children inherit it. Killing a supervisor left its `sleep 600`
alive, reparented to systemd, still holding the lock -- and then every relaunch
exited 0 as "another run holds the lock", silently. Every sleep in these scripts
now runs as `sleep N 9>&-`, and `ensure_all.sh` additionally sweeps any lock
holder whose command line is not the script itself.

**`pkill -f` / `pgrep -f` match the caller.** The pattern matches the command
line of the shell running the command, so `pkill -f` kills its own caller
(exit 144) and `pgrep -f` reports phantoms. Every match here walks `/proc` and
excludes `$$` plus every ancestor by PID. Hit three times in this project.

## Commands

```bash
./supervise_reeval.sh     --status     # phase 1 progress
./supervise_presets10.sh  --status     # phase 2 per-stage progress
./chain_presets_after_reeval.sh --status
tail -f results/published_reeval.log
tail -f results/presets10.log
tail -f run/ensure_loop.out
```

Stopping: each `--stop` is scoped to its own run. The preset one matches on
`segName=qx`, `--seg qx` and `data/presets/preset_`, because phase 1 shares the
same `evaluate.py` and an unscoped match would kill it.

## Reboot -- ONE MANUAL STEP, still outstanding

The stack survives logout, SIGHUP, a closed terminal and quitting VS Code (all
processes are session leaders under `systemd --user`, `Linger=yes`). It does
**not** survive a reboot, because nothing re-launches it. Claude is sandbox-
blocked from installing boot persistence (both crontab and systemd unit writes
are refused as "Unauthorized Persistence"), so this step is yours:

```bash
./install_persistence.sh            # systemd --user timer (preferred)
./install_persistence.sh --cron     # crontab instead
./install_persistence.sh --status    # what is installed right now
```

`OnBootSec=90` covers the reboot; `OnUnitActiveSec=15min` is the belt-and-braces
repair. Both call the same `ensure_all.sh`. The installer also drops the stale
`@reboot` line that still points at `supervise_matched.sh`, a finished arm.

## What lands at the end

- phase 1: `results/table2_published_reeval.{json,tex}`
- phase 2: `results/table_preset_{balanced,energy,throughput}.{json,tex}`

Both via `code/aggregate_seeds10.py`, which is validated by `--expect-published`
(it reproduces all 20 published Table II values). The preset run is aggregated
once per preset, which is why stage C nests tags as `<preset>/s<seed>_<algo>`.

**Read before interpreting the preset tables:** all three presets are nearly
uncorrelated with station energy -- corr = -0.0182 / +0.0238 / -0.0507, against
-0.4182 for Eq. (1) -- because `R_network`'s energy term `tanh(E/400)` saturates
over this data's 1343-13459 mJ range. Energy differences *between* preset rows
are close to noise; the informative contrast is preset-family vs Eq. (1). See
`results/final/presets10/PROVENANCE.txt`.

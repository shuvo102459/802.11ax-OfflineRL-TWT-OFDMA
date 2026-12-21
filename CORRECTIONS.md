# Corrections — 2026-11-15 audit

Five numbers were wrong when this release was first assembled. All are corrected
in the paper, the README, the figures and the summary CSVs. This file exists
because some of them are also embedded in **generated artefacts and in the
pipeline scripts that produced the results** — rewriting those would misrepresent
what actually ran, so they are annotated here instead.

## 1–3. Derived values computed from already-rounded table figures

| claim | was | **is** | why |
|---|---|---|---|
| Dueling+CQL's share of the move | 92 % | **91 %** | $(194.1-149.6)/(194.1-145.5)=91.56$ from rounded inputs; $91.44$ at full precision |
| "the matched data adds a further 2.2 and …" | 4.1 J | **4.2 J** | $149.6-145.5=4.1$; $149.6168-145.4544=4.1624$ |
| "its whole … is the data" (IQL) | 3.4 J | **3.5 J** | $107.2-103.8=3.4$; $107.2313-103.7558=3.4755$ |

One habit caused all three: computing a difference or ratio from numbers that
had already been rounded to 0.1 J for display. Compute from the source, round
last. DQN+CQL's 95 % was unaffected — it is 95.19 % either way.

**Corrected in:** `paper/sections/results.tex`, `figures/new/fig_decomposition.*`,
`verify/check_claims.py`, `README.md`, `results/summary/config_vs_data.csv`.

## 4. Correlation between reward and station energy

| reward | was | **is** |
|---|---|---|
| energy-v2 reward (Eq. (2) in the current paper) | −0.418 | **−0.338** |
| inherited `balanced` | −0.018 | **−0.033** |
| inherited `energy` | +0.024 | **−0.007** |
| inherited `throughput` | −0.051 | **−0.059** |

The original figures could not be reproduced on any slice of the shipped data —
train, holdout or both give the corrected values. **The qualitative claim is
unaffected**: all three prior rewards remain under |0.06| while Eq. (2) is
5.7× to 52× stronger, so the saturation argument stands exactly as written.
`verify/check_data_claims.py` now pins all four, and passes 12/12.

### Where the superseded figures still appear, and why they were left

These are generated or historical, and are **not** corrected in place:

| file | what it is |
|---|---|
| `results/tables/table_preset_{balanced,energy,throughput}.json` → `config_note` | emitted by the aggregator during the run |
| `results/raw-evaluations/presets10/PROVENANCE.txt` | written by the pipeline during the run |
| `code/pipeline/run_presets10.sh` (header, and the note it prints) | the script as it executed |
| `code/pipeline/supervise_presets10.sh` (the `--config-note` it passes) | the script as it executed |
| `code/pipeline/UNATTENDED_RUNS.md` | written before the audit |
| `code/analysis/build_presets.py` (comment and a printed line) | the script as it executed |

Read the table above, not those strings. Nothing in the **paper** ever carried
these correlations — it states only the saturation span, which is correct and
verified: summed energy 1343–13459 mJ, `tanh(E/400)` spanning 0.997573 to
1.000000, sd 4.6e−05.

## 5. Two traps that caused the audit's own false alarms

- **`energy_mj` in the npz is PER STATION.** `R_network` sums over the 16
  stations *before* `tanh(·/400)`. Checking tanh on the raw column gives
  0.21–0.97 and looks like no saturation at all. The claim is about 16× it.
- **Correlation is scale-invariant**, so that ×16 can never explain a changed
  correlation. When the correlation moved and the range did not, that was the
  signal the number — not the units — was wrong.

## Not an error, but added in the same pass

The paper now states that all three winning methods **Pareto-dominate** the
hand-designed controller — less energy *and* more throughput (21.13, 20.07 and
19.88 against 19.22 Mb/s) — and gives the normalised metric the TWT literature
reports: **100.7 → 57.1 mJ/Mb for IQL, −43.3 %**, against the −37.7 % on energy
alone. This was absent, not wrong.

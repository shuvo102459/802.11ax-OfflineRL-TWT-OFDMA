# Reproducing and verifying this release

This release contains the frozen results, datasets, analysis scripts, and paper,
but not the original ns-3 simulation source tree. The simulation launch scripts
in `code/pipeline/` are archival: they refer to a sibling working tree named
`wifi6-twt-ofdma-v2/`, which is not part of this release. The historical
commands and runtime estimates from that environment are therefore not
reproducible from this checkout alone.

## Rebuild the paper from the shipped results

From the repository root, run:

```bash
./run_all.sh --paper-only
```

This regenerates the paper artifacts from the frozen results without launching
ns-3. The scripts under `code/analysis/` can also regenerate tables, figures,
and summaries from the shipped evaluation records; see `README-release.md` for
examples.

## Verify the claims and data

```bash
python3 verify/check_claims.py
python3 verify/check_data_claims.py
sha256sum -c MANIFEST.sha256
```

The claim checker verifies statements in the built paper, the page limit, and
selected release consistency constraints. The data checker recomputes dataset
statistics and reward-correlation claims from the shipped `.npz` files. The
manifest check verifies the integrity of the files listed in
`MANIFEST.sha256`.

## Re-running the ns-3 simulations

A complete simulation rerun requires the original ns-3 working tree, simulator
build, and runtime environment used for the archived campaigns. Those sources
and campaign scripts are not included here, so this release does not provide a
standalone end-to-end ns-3 reproduction procedure. The archived pipeline
provenance and run scripts are retained under `code/pipeline/` for reference.

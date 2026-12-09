# Matched spectral consistency and texture recognition on held-out speeds

For each physical specimen, the diagnostic compares its source-speed spectral reference with its mean spectrum at a held-out target speed. It evaluates recognition on those same target acquisitions using previously frozen predictions. Cluster contributes 118 specimens at 20 and 60 mm/s for each of two source-training splits. Lima contributes 12 specimens at 40 mm/s. The archived analysis was planned after the original target results had been examined.

## Replay from the compact data

Run these commands from this directory in a Python 3.12 environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py --out replayed
```

The script checks every file listed in `SHA256SUMS`. It recomputes the 484 pairs of JS divergences and recalls from the released centroid arrays and the 4,972 paired predictions, both corrected-minus-spatial differences, all five specimen-weighted panel summaries and six pooled target scores. It verifies source/target disjointness, matched target indices, counts and panel membership. The CSVs in `replayed/` are freshly written. Use `python replay.py` for a read-only check. Each output-directory argument here requires a new directory.

Each array in `data/spectral_means.npz` has shape (484, 128). The row order follows `data/per_specimen.csv`. Keys combine `source` or `target` with `spatial` or `corrected`. Source means weight each source speed equally within specimen. Target means weight the eligible acquisitions equally within specimen and speed. JS uses two probability vectors, equal mixture weights and natural logarithms. Recognition uses percentage recall per specimen. Each panel weights specimens equally. Cluster repeat1 shares physical specimens and speed-only targets with repeat0. The 484 specimen-condition rows and the 4,972 paired predictions include these repeated observations.

## Rebuild from a completed study

Obtain the study programs and follow the parent repository's [full study guide](https://github.com/cccc0825/tactile-spectral-consistency/blob/main/docs/FULL_STUDY.md) to acquire the two public datasets, construct the PSD archives, freeze source selections and run the Cluster and matched Lima SVM target evaluations. The build below reads the resulting `outputs/` tree. It requires the two PSD archives, the archived split definitions, final theta and settings, original evaluation receipts, both methods' acquisition-level predictions and the study transform implementation. The exact logical names are listed in `provenance/historical_inputs.json`. No CNN result is read by the diagnostic. The upstream guide documents the complete study's dependencies and release ordering.

```sh
python rebuild.py --outputs /path/to/completed-study/outputs --out matched-rebuilt
```

This re-executes bin integration and normalization, applies the saved response coefficients, reconstructs both sets of source and target centroids, matches the saved predictions and writes the diagnostic tables. It binds regenerated inputs to their own freeze/evaluation receipts. It checks pooled recalls against `outputs/research_v2/analysis/scores.csv` if present. Otherwise it uses the six published speed-domain reference score rows in `data/reference_scores.csv`. For a fresh run with different predictions, pass its independently generated pooled-score table using `--scores path/to/scores.csv`. A discrepancy stops the comparison and is recorded in the new run log. The original full score table hash is in the historical input list. The compact replay needs only the files in this release.

To extract the paired per-acquisition CSV from archived prediction files with the six historical hashes, run:

```sh
python export_paired.py --outputs /path/to/completed-study/outputs --out paired_predictions.csv.gz
```

The released CSV contains only dataset, split, original row index, specimen identifier, target speed and the two predicted identifiers. Historical source and target row memberships are available in `data/membership.json`. In a fresh study, timestamps and paths within freeze/selection receipts may change; the exporter deliberately checks the six archived prediction files. The compact replay shares the archived centroids and target decisions. It checks downstream arithmetic. The rebuild additionally checks grouping from processed sensor spectra and frozen parameters. Reacquisition of raw recordings requires the upstream providers.

## Lineage and scope

The original diagnostic finished on December 3, 2026. `provenance/original_diagnostic.py` is its byte-identical program snapshot. `historical_inputs.json` maps the recorded input hashes to logical names. Paths beginning with `outputs/` are relative to the completed study. `diagnostic/run.py` denotes the archived program snapshot, and the other `diagnostic/` entries identify the original full protocol and its local freeze receipt. `PROTOCOL.md` reproduces its fixed numerical definitions and `provenance/original_protocol.freeze.json` preserves the hash and timestamp for the original protocol. The portable rebuild hashes the published extract, relocates input lookups and output paths, and accepts optional score-table input. See `provenance/verification.json` for the replay against a locally completed study.

The observed changes in JS and recall are descriptive for the tested pipeline and specimens. Each method used frozen parameters and predictions. The earlier Cluster and Lima target decisions had been inspected when this matched analysis was designed.

## Dataset credits and changes

- Cluster Haptic Texture Dataset v5, by Michikuni Eguchi, Tomohiro Hayase, Yuichi Hiroi and Takefumi Hiraki. The study resampled central acquisition windows, derived Welch spectra, integrated spatial spectral bands and computed per-specimen source/target centroids, contrasts, predictions and recalls for speed-only target acquisitions. [Dataset v5](https://doi.org/10.6084/m9.figshare.29438288.v5), [associated article](https://doi.org/10.1038/s41597-026-06760-z), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Multimodal Tactile Texture Dataset v1, by Bruno Monteiro Rocha Lima, Thiago Eustaquio Alves de Oliveira and Vinicius Prado da Fonseca. The study derived spectra from the filtered and windowed IMU channels, integrated spatial spectral bands and computed centroids, contrasts, predictions and recalls for the held-out speed. [Dataset v1](https://doi.org/10.17632/n666tk4mw9.1), [associated article](https://doi.org/10.1016/j.dib.2023.109590), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The package distributes derived research outputs. The original recordings remain with their providers. Upstream notices and the status of the study code are documented in the [parent repository's attributions](https://github.com/cccc0825/tactile-spectral-consistency/blob/main/THIRD_PARTY.md).

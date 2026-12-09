# Reconstruct the spectral data and replay

From this directory, run:

```sh
python3 prepare_spectra.py
```

This standard-library command joins the eight parts in `data/spectral_parts/` and verifies the byte length and SHA-256 of the original `data/spectral_means.npz`. Running it again verifies the existing file.

Set up the Python environment from [README.md](README.md), then run:

```sh
python replay.py --out replayed
```

Use a new output directory each time. The script checks the archived manifest and regenerates `per_specimen.csv` and `summary.csv`.

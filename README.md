# Orographic precipitation and the last glaciation of the Uinta Mountains

This package tests whether spatial differences in snowfall can explain the
436 m westward drop in reconstructed glacier equilibrium-line altitude
across 23 Uinta Mountain glaciers. It compares uniform and terrain-dependent
precipitation under two cooling scenarios and evaluates the moisture required
by the fitted storms.

Start with the [results and limitations](docs/validation.md).
The [calculation guide](docs/methods.md) maps the calculations to scripts and
files. The results archive includes the fitted parameters, posterior samples,
sensitivity results, checks on Tables S1–S11 and seven figures.

## Get version 1.0.0

Download `uinta-v1.0.0-code.zip`, `uinta-v1.0.0-inputs.zip`,
`uinta-v1.0.0-results.zip` and `SHA256SUMS` from the
[Zenodo archive](https://doi.org/10.5281/zenodo.25638312) or the matching
[GitHub release](https://github.com/galewsky/uinta-orographic-precipitation/releases/tag/v1.0.0).
Use an empty directory containing these four files. The results archive is
optional if you plan to run the full analysis from scratch.

```sh
shasum -a 256 -c SHA256SUMS
unzip -q uinta-v1.0.0-code.zip
unzip -q uinta-v1.0.0-inputs.zip
unzip -q uinta-v1.0.0-results.zip
```

Linux users can use `sha256sum -c SHA256SUMS`. If you checked out the Git tag,
extract just the input and result archives into the checkout. GitHub's
automatic source archives omit both datasets.

## Set up Python and verify the results

Use Python 3.12. The tested environment on Apple silicon used 3.12.9.
Run the commands in the directory containing `run.py`. On macOS 14, install
the Xcode command line tools and the NetCDF C library first (for example,
`brew install netcdf`). The [netCDF4 wheels](https://pypi.org/project/netCDF4/1.7.6/#files)
for macOS require version 15 or later. The macOS 14 test used a source build.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python run.py smoke
python prepare_glaciers.py
shasum -a 256 -c build/RESULTS.sha256
python run.py verify
```

The smoke tests work with just the code archive. The additional setup command
fetches the glacier inventory directly from the [Paleoglaciers Working Group](https://paleoglaciers.org/).
It verifies the original features, then reconstructs and checks the 23 projected
outlines. To work offline, pass `--geojson /path/to/paleoglacier-uinta.geojson`
with a matching provider export. Save a local copy of that export for future use.
All analysis and verification commands run offline once setup is complete.

The last two commands above use the results archive. Check its hashes before
running the analysis, which rewrites some diagnostics. The verification tests
check numerical values against independent reference files and compare the
figures' labels and numbers. The [validation notes](docs/validation.md)
explain the netCDF4 version choice, tolerances and limitations.

## Run the calculations

| Command | What it does |
| --- | --- |
| `python run.py test` | Check inputs, physics and numerics, including comparisons with OGGM. |
| `python run.py main --out build-main` | Fit both cooling cases, uniform controls and weighted alternatives. Reconstruct the posterior maps. |
| `python run.py full --out build-full` | Recompute the main fits, terrain response, water limits, sensitivities, cross-validation, tables and figures. Run all tests. |
| `python run.py verify --out build-full` | Check a completed full run. |
| `python run.py figures --out build-full` | Redraw the seven figures from that run. |

Use a fresh output directory for each main or full run. Allow several GB of
disk space and memory. The default is three workers. Use `--workers 1` to
reduce concurrency. Each stage writes a log under the output directory.
Set `UINTA_FONT=dejavu` to reproduce the release figures on machines with
Helvetica Neue installed. No TeX installation is required.

For a quick look at the numbers, open `build/fits/fits.csv`,
`build/sensitivity/column_check.csv` and `build/table-checks.csv`.
The [source](src), [workflow](workflow) and [tests](tests) use
[checksums.sha256](checksums.sha256) to identify 231 study inputs and
60 reference files. The inversion reads no answers from the references.

## Citation and terms

Galewsky, J. (2026). *Replication package for Orographic Precipitation and
the Last Glaciation of the Uinta Mountains* (Version 1.0.0). Zenodo.
[doi:10.5281/zenodo.25638312](https://doi.org/10.5281/zenodo.25638312).
Machine-readable metadata are in [CITATION.cff](CITATION.cff).

The original analysis code
is licensed under [MIT](LICENSE). Joseph Galewsky's original results and figures
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See [data sources and reuse](DATA-SOURCES.md) for the separate terms and
citations for the observations, terrain, glacier inventory and climate output.

# Calculation guide

## Files and provenance

The units are meters for altitude, days for duration, and millimeters of water
equivalent for precipitation and column water vapor. A positive westward ELA
drop is the northern mean minus the western mean. The comparison gives each
glacier equal weight within its region. Regional ratios and paired differences
are formed within draws before summarizing them.

| Calculation | Entry points | Output under the selected run directory |
| --- | --- | --- |
| SNOTEL baseline, glacier areas, ten GCM winters and atmospheric selection | [input_checks.py](../workflow/input_checks.py), [boundaries.py](../workflow/boundaries.py) | `logs/input_checks.log`, `sensitivity/layers.csv` |
| Weather weights, moist stability and paired scale heights | [states.py](../src/states.py), [thermo.py](../src/thermo.py), [invert.py](../src/invert.py), [columns.py](../workflow/columns.py) | `logs/columns.log` |
| Terrain response, background and strip limits | [forward.py](../src/forward.py), [forward_background.py](../src/forward_background.py), [flow.py](../src/flow.py), [terrain.py](../workflow/sensitivity/terrain.py) | `sensitivity/tau*.npz` |
| Seasonal balance, likelihood, inversion and mapped posterior | [balance.py](../src/balance.py), [likelihood.py](../src/likelihood.py), [refit.py](../src/refit.py), [fields.py](../workflow/fields.py) | `fits/fits.csv`, `fits/posterior-*.npz`, `fits/fields-*.npz` |
| Alternative ELA reconstructions and omitted valleys | [core.py](../workflow/sensitivity/core.py), [reconstruct.py](../workflow/sensitivity/reconstruct.py), [benchmark.py](../workflow/sensitivity/benchmark.py), [gradient.py](../workflow/sensitivity/gradient.py) | `sensitivity/reconstruction.csv`, `gradient.csv`, `aarfits.csv` |
| Selection, topography, melt and storm sensitivities | [screen.py](../workflow/sensitivity/screen.py), [spatial.py](../workflow/sensitivity/spatial.py), [suite.py](../workflow/sensitivity/suite.py), [checks.py](../workflow/sensitivity/checks.py) | `sensitivity/inflow.csv`, `spatial.csv`, `sensitivity.csv`, `additional.csv` |
| Moisture and fixed-column experiments | [atmosphere.py](../workflow/sensitivity/atmosphere.py), [fixed.py](../workflow/sensitivity/fixed.py), [column_check.py](../workflow/sensitivity/column_check.py), [information.py](../workflow/sensitivity/information.py) | `sensitivity/stages.csv`, `fixed_summary.csv`, `column_check.csv`, `information.csv` |
| Independent numerical checks | [robustness.py](../workflow/sensitivity/robustness.py), [resample.py](../workflow/sensitivity/resample.py), [resolution.py](../workflow/sensitivity/resolution.py), [holdout_audit.py](../workflow/sensitivity/holdout_audit.py) | `sensitivity/grid_check.csv`, `independent_states.csv`, `resolution.csv`, `holdout_audit.csv` |
| Manuscript comparisons | [tables.py](../workflow/tables.py), [figure scripts](../workflow/figures), [reproduction tests](../tests/test_reproduction.py) | `table-checks.csv`, `figures/*.pdf` |

The folders under `inputs/` retain their project names for traceability.
The analysis begins with regional extracts, station records, a transcribed
western table, gridded terrain and prepared model inputs. See the
[source list](../DATA-SOURCES.md) for provenance and terms.

* `inputs/glaciers.csv` records the retained targets, source feature IDs
  and Laabs 2011 IDs. The paired GIS and station files are in
  `uniform-precipitation-western-v1`, `bayesian-sb-western-v1`,
  `mountain-constraints-v1` and `full-glacier-inverse-v1`.
  Only the 23 matched targets enter the fits. The two Bear Basin polygons
  are handled together. The published Bear Basin ELA is preserved.
  The public download contains 229 input files. The other two are the
  inventory export and a projected GeoPackage created during setup.
  [prepare_glaciers.py](../prepare_glaciers.py) checks a hash of all 56
  source features sorted by ID. It also checks each of the 23 projected
  shapes with its target ID after normalizing ring order and rounding to
  the nearest millimeter for comparison only. The calculation retains
  full precision. This allows the provider to change feature order and
  the GeoPackage writer to include a new timestamp. Unused legacy layers
  and exploratory sites are omitted from the regenerated GeoPackage.
* `gcm-seasonal-capacity-v1` contains 50 daily MPI-ESM1-2-LR extracts and
  download metadata. `gcm-precipitation-v1` supplies the seasonal check.
  `thermodynamic-inversion-v1` and `gcm-informed-west12-v1` supply the
  prepared profiles. The latter also contains 130 signed terrain blocks.
* `manuscript/reproducibility/four_case` holds the archived temperature
  comparisons and strip ceilings. The four-case label is the original
  directory name. Both the main and sensitivity solvers use the revised
  212-day season. The legacy response file supplies temperature arrays.
  Phase and melt curves are rebuilt from the temperatures.
* `orographic-ela-v2`, `sources` and `publication-figures` supply digital
  elevation, highstand lake data, and map inputs. This package starts with
  the geographic subsets, without resampling the global source products.
* `reference/main` holds the original fitted results. `reference/review`
  preserves comparison tables including the gradient and vapor summaries.
  Earlier exploratory rows remain there for provenance.
  Tests compare the THAR and AAR results used by the paper. The active
  crosswalk uses Laabs ID 179 for South Fork. A superseded assignment
  is exercised separately in the zero-precipitation audit.
* `reference/tables.json` records the reported cells and precision in the
  supplement. `reference/figure-labels.json` and `reference/figure-text.json`
  record the labels and numbers in the seven paper figures. These files
  serve only as test targets.

## Numerical conventions

The main fit evaluates 15,536 atmospheric states on 84 duration and 200
background midpoints. The likelihood solver uses ordered glacier cell
contributions and exact piecewise-linear mass-balance breakpoints. The map
replay recomputes the signed response before adding background and clipping.
The independent annual zero-balance calculation uses bisection. The 8,192
draws per temperature are compared with the main reference arrays. The
second solver uses a different formulation of the interpolation and
typically 16,384 draws. It is the source for sensitivity comparisons.
Small differences between summaries from these two samplers are expected.

The full run recalculates the archived inputs where practical and checks
them against the prepared arrays used in fitting. It checks all 130 terrain
blocks against newly evaluated Fourier responses. Additional prognostic
runs use a second random seed for log scale height, 500 m and 250 m
terrain, and a finer grid for the fixed-moisture comparison. The original
code for the terrain refinement and inflow threshold experiments was absent
from the earlier archive. The new implementations repeat the documented
methods. The terrain sample uses a new seed, 261224.

## Checking a later supplement

From the package directory, with the tested Python active, use the following
command. Pass an absolute path to the desired supplement. The script reads
that file and updates only the comparison CSV under `build/`. If the table
structure changes, update the parser before interpreting differences.

```sh
PYTHONPATH=src python workflow/tables.py --supplement /path/to/supporting-information_jg2.tex
```

The default `python run.py verify` checks against the published package's snapshot.
For an existing run in another location use `--out`. The Python tests
compare numerical arrays and tolerances, while the supplement check uses
the precision of each printed cell. The figure check is sensitive to
changes in text and numbers but cannot detect every layout issue.

The seeded calculation can respond to small differences between math
libraries or processors. Investigate any mismatched sample indices or
numerical values before updating a reference.

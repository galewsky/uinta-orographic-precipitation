# Uinta analysis validation

## Scientific interpretation

The calculations reproduce the contrasts reported in the paper. The main
qualification concerns the interpretation of moisture. Holding the lowest-level
temperature fixed while increasing column water vapor in the Smith–Barstad model
also makes the temperature decrease more slowly with height. This matters when
asking how much water the lake might have supplied.

### Can we get the fitted vapor just by saturating the GCM air?

For each of the 7,768 eligible GCM profiles, we retained the original pressures
and temperatures, replaced specific humidity by its liquid-water saturation
value from the lowest level through 100 hPa, and retained the original specific
humidity above that level. We integrated layer mass times specific humidity,
paired that column with both sampled scale heights, and used each stage's weights.
The separate calculation in [column_check.py](../workflow/sensitivity/column_check.py)
reproduced the archived saturation diagnostic to within 0.000001 mm.

Both scale heights for a profile have the same saturation value but can have
different weights. Interpolating between cumulative weight midpoints makes
the median slightly sensitive to the order of these ties. We use the scalar
NumPy 2.2.6 sort order of the original calculation on both platforms. As a
check, combining the two weights before sorting changed each estimated
median gain by less than 0.00001 mm. Both still round to 1.6 mm.

| Distribution | Median modeled W (mm) | Median paired saturation column (mm) | Median paired W / saturation | Weight above saturation reference |
| --- | ---: | ---: | ---: | ---: |
| After the water budget, before the ELA fit | 11.30 | 8.49 | 1.31 | 85.0% |
| 9.3 K cooling | 12.93 | 8.05 | 1.64 | 94.7% |
| 5.0 K cooling | 18.78 | 9.46 | 1.98 | 99.9% |

These are **fractions of probability weight**. They do not count individual
storms. The ratios use paired values before taking the median. The comparison
holds each original GCM temperature profile fixed. The modeled storm has a
different vertical temperature structure and a prescribed exponential vapor
profile, so this result does not imply supersaturation of the modeled storm.
Even before the glacier observations enter the calculation, the constraints
select relatively deep moist layers.

The practical conclusion is that adding humidity alone at the GCM temperatures
would generally be insufficient. The inferred vapor excess depends on the
assumed vertical structure. It cannot be attributed directly to lake evaporation.

### How large is the moisture deficit?

For every sampled state, subtract its original GCM vapor column from each
of the two alternatives before taking weighted medians. Saturating the GCM
air at fixed temperatures adds 1.56 mm in both cooling cases. The fitted
columns exceed the original columns by 6.65 and 10.58 mm. These are paired
differences. Subtracting medians from the table above gives different values.

At 7.5 m/s a 190 km crossing takes 7.04 hours. Over seven hours, a latent
heat flux of 120 W/m² supplies 1.21 mm, assuming all of it remains in the air.
Supplying the full paired excess would require about 660 and 1,049 W/m².
Using the paper's rounded 6.7 and 10.6 mm gives 665 and 1,052 W/m².
This calculation compares scales. It does not estimate actual lake evaporation
or account for changes in atmospheric temperature and mixing during transit.
See `build/sensitivity/column_check.csv` for both calculations.

## Numerical findings

| Quantity | 9.3 K cooling | 5.0 K cooling |
| --- | ---: | ---: |
| Reconstructed westward ELA drop | 436 m | 436 m |
| Uniform precipitation, signed drop | −73.57 m | −73.00 m |
| Orographic precipitation, drop | 414.96 m | 423.82 m |
| Uniform / orographic RMSE | 251.36 / 53.68 m | 251.05 / 50.61 m |
| West / north annual precipitation | 3,081 / 1,302 mm | 5,946 / 3,755 mm |
| Original GCM columns meeting the 100 m RMSE criterion | 114 | 12 |
| Model dates represented by those profiles | 42 | 9 |

A positive drop means the northern mean is higher. Both main orographic fits
reproduced all 8,192 saved draws per cooling, including atmospheric indices,
duration, background, precipitation over each glacier and modeled ELAs.
The control and orographic fits using weighted northern ELAs also reproduced
the recorded results. The ELA drop from accumulation areas was 441.625 m.

* **Temperature matching.** A profile at a boundary of the 5 K window in
  Figure 4 can move in or out if a CSV reader rounds the temperature
  differently. We use the same decimal conversion for both sets of
  temperatures and check every matched median and 95th percentile against
  the archived calculations. A separate calculation using the original
  single-precision Kelvin temperatures for the window boundaries changed
  individual quantiles by at most 0.0047 mm. The reported ratios and
  percentages in Table S9 were unchanged at the printed precision.
* **Numerical grid.** Tripling the number of duration and background intervals
  to 252 and 600 retained the original grid points. The counts at 100 m
  remained 114 and 12, even after extending the background ceiling to 8,000 mm.
  At 75 m, the cold count rose from 40 to 42. Exact counts are sensitive to
  the chosen error criterion. See `build/sensitivity/grid_check.csv`.
* **Moisture sampling.** Holding the GCM profiles fixed and drawing two new
  scale heights per profile with seed 261217 gave modeled drops of 414.25 and
  425.56 m and median vapor columns of 13.23 and 18.45 mm. The original
  medians were 12.93 and 18.78 mm. The two runs support the same physical
  interpretation. Differences of a few tenths of a millimeter should carry
  little interpretive weight. A single repeat measures sensitivity to the seed.
  It cannot establish a confidence interval. See `build/sensitivity/independent_states.csv`.
* **Terrain resolution.** A new sample of 128 draws per cooling on a 500 m grid
  changed the median drop by +2.52 and +2.10 m. Replaying 64 of those draws at
  250 m changed it by +3.38 and +2.85 m. The comparison holds storms fixed and
  uses higher-resolution topography only within the local elevation raster.
  See `build/sensitivity/resolution.csv`.
* **Predictive performance.** In the five omitted groups, the orographic RMSEs
  were 75 and 64 m for THAR and 90 and 83 m for accumulation areas. The empirical
  western gradient gave 65 and 62 m for THAR. The two-region fit gave 69 m at
  both temperatures for accumulation areas. These comparisons reinforce a
  distinction already in the paper. Uniform precipitation performs poorly and
  the terrain model produces the observed contrast, while simple empirical
  patterns can compete in prediction. See `build/table-checks.csv`.

## Defect found during testing

For an omitted glacier with zero precipitation, the sensitivity solver could
return an arbitrary height at which melt ceased. With zero snowfall there is
no unique zero-balance altitude. The local sensitivity solver now flags this
as undefined. The main likelihood already rejected nonpositive totals. A
guard stops a reported cross-validation fit if it encounters an undefined ELA.

The issue occurred in one draw for South Fork Ashley Creek, ID 1, when the
earlier exploratory assignment for a different glacier, South Fork, ID 23,
was used. The paper uses Laabs ID 179 for South Fork. A separate diagnostic
retains the obsolete assignment. All 1,638,400 predictions in the
current two reconstructions, two cooling cases and block and pair holdouts
had positive precipitation. This count includes the pair experiment in
addition to the five-block comparison. No reported result changed.
See `build/sensitivity/holdout_audit.csv`.

## Scope and limits

* All 105 tests passed. The suite includes 230 direct OGGM 1.6.3 comparisons,
  flat and sinusoidal terrain, synthetic recovery, exact budget checks and
  paired reference comparisons. The largest ELA difference from OGGM was
  below 0.000001 m. The maximum budget-limit discrepancy across 15,536
  recomputed states was below 0.0000000000002 mm per active day.
* All 951 checked cells in Tables S1–S11 agreed at the printed precision.
  Seven figure PDFs were regenerated and checked for page structure, labels
  and numbers with both Helvetica Neue and DejaVu Sans. The DejaVu figures
  were also inspected visually. PDF bytes and spacing can differ by platform.
* A clean run with the original inventory and a second run with a fresh
  provider download gave identical fits, sampled posterior arrays, mapped
  ensembles and glacier area weights. Both started in empty output directories.
* The initial runs used netCDF4 1.7.4. Its [NumPy array-size warning](https://github.com/Unidata/netcdf4-python/issues/1354)
  also appeared after a local rebuild. The release pins 1.7.6. A clean
  installation passed all 105 checks with runtime warnings treated as errors.
  The two readers, h5py and netCDF4, agreed exactly for every variable in
  both NetCDF inputs. Running the seasonal calculation again with 1.7.6
  produced a byte-identical table for all 70 months. The inversion works
  from the prepared arrays and does not import netCDF4.
* The checks start with the local data extracts and archived geographic
  products. They do not validate the field reconstructions, the choice of
  the ten model winters, the GCM climate or the source of the water.

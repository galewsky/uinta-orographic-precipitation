# Data sources and reuse

Joseph Galewsky licenses his original analysis code under MIT and his original
numerical results and figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
When reusing the results or figures, credit Joseph Galewsky, cite version 1.0.0
of *Replication package for Orographic Precipitation and the Last Glaciation
of the Uinta Mountains*, link to the license and indicate changes. Credit the
original data providers below. Third-party material retains its own terms.
No endorsement by the author or data providers is implied.

## Atmospheric data

* J. Jungclaus and colleagues (2019), [MPI-M MPI-ESM1.2-LR model output
  prepared for CMIP6 PMIP lgm](https://doi.org/10.22033/ESGF/CMIP6.6642),
  Earth System Grid Federation, member `r1i1p1f1`, native grid `gn`,
  version 20190710. We acknowledge the World Climate Research Programme,
  MPI-M, DKRZ and ESGF for producing, coordinating and distributing these
  simulations. See the [current license and history](https://www.wdc-climate.de/ui/cmip6?input=CMIP6.PMIP.MPI-M.MPI-ESM1-2-LR.lgm).
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) supersedes the
  original CC BY-SA notice in the NetCDF metadata.
* We extracted ten October–April seasons of daily temperature, specific
  humidity, horizontal wind and surface pressure (`CFday`, `ta/hus/ua/va/ps`)
  over the upstream region. The five `download-*.json` files document the
  remote files, catalog checksums and local extracts. Whole-file catalog
  checksums are distinct from hashes of the extracted arrays. We computed
  profile statistics, filtered the profiles and generated terrain responses.
  The monthly precipitation file (`Amon pr`, model years 1850–1869) is
  unchanged. The years are model labels for an LGM experiment.
* USDA Natural Resources Conservation Service, National Water and Climate
  Center, [Air and Water Database](https://wcc.sc.egov.usda.gov/reportGenerator/).
  The monthly SNOTEL reports retain the provider's notice on revisions, sensor
  bias and liability. We calculated station means and lapse-rate corrections
  for the glacier sites. The small one-year climate file initializes the
  OGGM mass balance test.

## Topography and reconstructions

* U.S. Geological Survey, [3D Elevation Program](https://www.usgs.gov/3d-elevation-program/).
  We used geographic subsets on 100 m and 1 km grids. USGS makes these
  elevation products available without use restrictions.
* C. Y. Chen and A. C. Maloof (2017), [Lake Bonneville datasets and
  supplementary materials](https://doi.org/10.17632/fhvsfjx7j6.1), Mendeley
  Data, version 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  See also the [associated article](https://doi.org/10.1016/j.quascirev.2016.12.019).
  We include the original depth raster. Its positive-depth mask sets lake
  coverage in the terrain model and supplies the simplified shoreline on maps.
* Paleoglaciers Working Group, [Western US Paleoglacier Outlines](https://www.arcgis.com/home/item.html?id=986e72e3618048e1823d631f54f3cda5),
  Uinta subset from [J. S. Munroe and B. J. C. Laabs (2009)](https://doi.org/10.34191/MP-09-4DM),
  Utah Geological Survey, Miscellaneous Publication 09-4DM. The public
  archives omit the inventory polygons and the projected GeoPackage.
  `python prepare_glaciers.py` requests the original features from the
  [provider](https://paleoglaciers.org/), projects them into UTM zone 12N
  and combines the two Bear Basin pieces. We include the site IDs,
  calculated area weights and maps used to report the analysis.
* Glacier elevations and alternative reconstructions come from
  [C. G. Oviatt (1994), Table 1](https://doi.org/10.34191/M-156),
  [J. S. Munroe and D. M. Mickelson (2002), Table 2](https://doi.org/10.3189/172756502781831331),
  J. S. Munroe (2005), *Glacial geology of the northern Uinta Mountains*,
  Utah Geological Association Publication 33, pp. 215–234, and
  [B. J. C. Laabs and colleagues (2011)](https://doi.org/10.1016/j.yqres.2011.06.016).
  The analysis pairs published numerical values with inventory IDs
  in `inputs/glaciers.csv`. The western transcription also includes our
  calculations from toe and headwall altitudes.

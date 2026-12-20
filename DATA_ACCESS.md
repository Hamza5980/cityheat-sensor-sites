# Data access, licences and restrictions

No raw data, derived station-level data or coordinates are included in this package. Download each source and place
it as shown; the scripts expect these paths.

| Data | Source | Licence | Place in |
|---|---|---|---|
| FAIRUrbTemp v2 (12 European networks) | University of Bern BORIS Portal, doi:10.48620/93247 | CC BY | `29994877/` (zip files unchanged) |
| Madison network (WSC), ver 26 | Environmental Data Initiative, knb-lter-ntl.324.26, doi:10.6073/pasta/c081cf30530984ef2a96c3202655ab9f (browser download; the PASTA API refuses scripted revision listing) | CC BY 4.0 | `data/external/madison/raw/knb-lter-ntl/` |
| Twin Cities network | Data Repository for the University of Minnesota, doi:10.13020/r4pc-4x10 (Instrument.zip unpacked; Metadata/Sensor_Info.xlsx) | CC BY-NC-ND 3.0 US | `data/external/twincities/raw/` (HOBO files and `Metadata/Sensor_Info.xlsx` in `raw/HOBO/`) |
| Landsat 8/9 C2 L2 surface temperature | Microsoft Planetary Computer, `landsat-c2-l2` (USGS, doi:10.5066/P9OGBGM6); fetched by `code/21_download_landsat.py` | public domain | `data/maps/lst_landsat/` |
| MODIS MYD11A1.061, ECOSTRESS ECO_L2T_LSTE.002 | NASA AppEEARS (free Earthdata login, typed at the prompt; never stored); fetched by `code/22_download_appeears.py` | public | `data/maps/appeears/` |
| ERA5 wind and cloud | Open-Meteo archive, doi:10.5281/zenodo.7970649; `code/24_download_weather.py` | CC BY 4.0 | `data/weather/` |
| WorldCover 2021, Copernicus DEM, GHSL building height E2018, LCZ map v3 | `code/download_maps*.sh` | CC BY 4.0 / Copernicus licence | `data/maps/` |
| UrbClim heat-island maps | EEA (record 45b703bb-d4f3-4eaa-8b73-13fde2041f01); `code/23_download_urbclim.py` | EEA | not used: service unavailable during the study |

## Restrictions

- **Amsterdam coordinates.** Public FAIRUrbTemp coordinates are rounded to about 1 km. The network operator supplied
  exact coordinates for this study on condition that they are not published. They are not in this package. A
  reproducer needs the operator's permission (contact the network, Ronda et al. 2017, doi:10.1175/BAMS-D-16-0297.1);
  with it, the file goes to `data/private/coords_override.csv` (columns city, file_key, latitude, longitude) and
  `code/cityheat.py` uses it. Derived Amsterdam station-level files (map features, free-map values, patterns) must not
  be published either.
- **Twin Cities.** The licence (CC BY-NC-ND 3.0 US) allows analysis and publication of results but not of derived
  data, so no Twin Cities station-level file may be redistributed. Only city-level results are in `expected/`.
- **Turku.** Coordinates are rounded to about 100 m in the public metadata; satellite values use a 500 m radius.
- **Credentials.** The AppEEARS script asks for the Earthdata login interactively and keeps it in memory only.

## What this package contains, and what it does not

- `expected/` holds only city-level or design-level result tables, the figures and the number-check output. A scan
  for station identifiers and coordinate columns found none (Madison and Twin Cities audit summaries give counts
  only).
- No raw data, hourly series, map features, free-map station values, greedy caches, logs or intermediate files are
  included; `.gitignore` excludes `data/` and `results/`.
- `config/download_areas_v13.json` holds download boxes computed from the public (rounded) FAIRUrbTemp coordinates
  and from Madison's CC BY coordinates; the Twin Cities box is recomputed locally by `code/29_external_areas.py`.
- The earlier public repository history (settings v1-v13 revision and earlier-stage code and results) was checked on
  20 Dec 2026 for Amsterdam coordinates, Twin Cities files and credentials; none were found.

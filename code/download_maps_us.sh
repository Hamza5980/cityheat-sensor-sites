#!/bin/bash
# Map layers for the external test cities (Madison, Twin Cities): settings v13 external_test.map_features.
# Same products as download_maps.sh and download_maps2.sh: ESA WorldCover 2021 v200, Copernicus DEM GLO-30,
# GHSL GHS-BUILT-H R2023A (100 m). The global local-climate-zone map (download_maps3.sh) is already on disk.
# Tiles chosen from the download areas in config/download_areas_v13.json (code/29_external_areas.py):
#   Madison  W -89.70 S 42.90 E -89.13 N 43.30   -> WorldCover N42W090; DEM N42/N43 W090; GHSL R4_C11
#   TwinCities W -93.78 S 44.68 E -92.77 N 45.23 -> WorldCover N42W096 N42W093 N45W096 N45W093; DEM N44/N45 W094/W093; GHSL R4_C11
# Run from the 'City Heat' folder:   bash code/download_maps_us.sh      Safe to re-run: finished files are skipped.
D="$(cd "$(dirname "$0")/.." && pwd)/data/maps"; mkdir -p "$D/worldcover" "$D/dem" "$D/ghsl_height"; fail=0
get(){ dest="$1"; shift; if [ -s "$dest.done" ]; then echo "have $(basename "$dest")"; return; fi
  for round in 1 2 3; do for url in "$@"; do echo "downloading $(basename "$dest")  [$(echo "$url" | cut -d/ -f3)]"
    if curl -fL --retry 2 --retry-all-errors --retry-delay 3 --connect-timeout 20 -C - -o "$dest" "$url"; then echo ok > "$dest.done"; return; fi; done; done
  echo "FAILED: $(basename "$dest")"; fail=1; }
for t in N42W090 N42W096 N42W093 N45W096 N45W093; do
  f="ESA_WorldCover_10m_2021_v200_${t}_Map.tif"
  get "$D/worldcover/$f" "https://esa-worldcover.s3.amazonaws.com/v200/2021/map/$f" "https://s3.eu-central-1.amazonaws.com/esa-worldcover/v200/2021/map/$f" "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/$f"
done
for t in N42_00_W090_00 N43_00_W090_00 N44_00_W094_00 N44_00_W093_00 N45_00_W094_00 N45_00_W093_00; do
  n="Copernicus_DSM_COG_10_${t}_DEM"
  get "$D/dem/$n.tif" "https://copernicus-dem-30m.s3.amazonaws.com/$n/$n.tif" "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/$n/$n.tif"
done
g="GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C11"
get "$D/ghsl_height/$g.zip" "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/$g.zip"
if [ -s "$D/ghsl_height/$g.zip.done" ] && [ ! -s "$D/ghsl_height/$g.tif" ]; then (cd "$D/ghsl_height" && unzip -o -q "$g.zip" "$g.tif" && echo "unpacked $g.tif") || { echo "FAILED to unpack $g.zip"; fail=1; }; fi
echo; du -sh "$D/worldcover" "$D/dem" "$D/ghsl_height"; if [ $fail = 0 ]; then echo "ALL DONE"; else echo "SOME DOWNLOADS FAILED - run the script again; finished files are skipped"; fi

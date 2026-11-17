#!/bin/bash
# Second map download for the City Heat project: building height (GHSL, 100 m) and the file list of the global local-climate-zone map.
# Run from the repository root:   bash code/download_maps2.sh
# Safe to re-run: finished files are skipped.
D="$(cd "$(dirname "$0")/.." && pwd)/data/maps"; mkdir -p "$D/ghsl_height" "$D/lcz" "$D/_listings"; fail=0
C="curl -fL --retry 4 --retry-all-errors --retry-delay 3 --connect-timeout 30"
echo "saving file listings (small)"
$C -o "$D/_listings/ghsl_height_tiles.html" "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/" || echo "could not list GHSL tiles"
$C -o "$D/_listings/zenodo_lcz_6364594.json" "https://zenodo.org/api/records/6364594" || echo "could not read the Zenodo record"
$C -o "$D/_listings/zenodo_lcz_latest.json" "https://zenodo.org/api/records/6364594/versions/latest" || echo "could not read the latest Zenodo version"
get(){ if [ -s "$2.done" ]; then echo "have $(basename "$2")"; return; fi; echo "downloading $(basename "$2")"; if $C -C - -o "$2" "$1"; then echo ok > "$2.done"; else echo "FAILED: $1"; fail=1; fi; }
get "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R3_C18.zip" "$D/ghsl_height/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R3_C18.zip"
get "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R3_C19.zip" "$D/ghsl_height/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R3_C19.zip"
get "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R3_C20.zip" "$D/ghsl_height/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R3_C20.zip"
get "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C18.zip" "$D/ghsl_height/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C18.zip"
get "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C19.zip" "$D/ghsl_height/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C19.zip"
get "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C20.zip" "$D/ghsl_height/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C20.zip"
echo; du -sh "$D"; ls "$D/_listings"; if [ $fail = 0 ]; then echo "BUILDING HEIGHT DONE"; else echo "SOME DOWNLOADS FAILED - run the script again; finished files are skipped"; fi

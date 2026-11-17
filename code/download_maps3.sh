#!/bin/bash
# Third map download for the City Heat project: global local-climate-zone map (Demuzere et al., Zenodo record 8419340, version 3, CC-BY, 1.38 GB).
# Run from the repository root:   bash code/download_maps3.sh      Safe to re-run: resumes a partial file.
D="$(cd "$(dirname "$0")/.." && pwd)/data/maps/lcz"; mkdir -p "$D"; F="$D/lcz_filter_v3.tif"
if [ -s "$F.done" ]; then echo "have lcz_filter_v3.tif"; exit 0; fi
if curl -fL --retry 8 --retry-all-errors --retry-delay 5 --connect-timeout 30 -C - -o "$F" "https://zenodo.org/api/records/8419340/files/lcz_filter_v3.tif/content"; then echo ok > "$F.done"; ls -lh "$F"; echo "ALL DONE"; else echo "FAILED - run the same command again (it resumes)"; fi

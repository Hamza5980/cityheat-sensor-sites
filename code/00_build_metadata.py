"""00_build_metadata.py - stack the per-city station and measurement metadata of FAIRUrbTemp into two tables.
Reads Final_Metadata.zip in place. Adds city_folder (the folder name in the zip, which matches the data zips).
Usage: python3 00_build_metadata.py <raw_dir> <interim_dir>
Writes <interim_dir>/station_metadata_all.csv and measurement_metadata_all.csv (all columns kept as text)."""
import sys, os, io, zipfile, pandas as pd
raw, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); z = zipfile.ZipFile(os.path.join(raw, 'Final_Metadata.zip'))
for kind in ['station', 'measurement']:
    parts = []
    for n in sorted(z.namelist()):
        if os.path.basename(n).startswith(kind + '_metadata_') and n.endswith('.tsv'):
            d = pd.read_csv(io.BytesIO(z.read(n)), sep='\t', dtype=str, keep_default_na=False, na_values=['']); d['city_folder'] = n.split('/')[-2]; parts.append(d)
    A = pd.concat(parts, ignore_index=True); A.to_csv(os.path.join(out, f'{kind}_metadata_all.csv'), index=False); print(kind, A.shape, list(A.columns))

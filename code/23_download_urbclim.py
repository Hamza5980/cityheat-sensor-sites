#!/usr/bin/env python3
"""23_download_urbclim.py - settings v13, free map 'urbclim'.

Downloads the EEA raster 'Urban Heat Island (UHI) intensity modelling, Jan. 2020' (UrbClim, 100 m, 100 European
cities, 2008-2017) from the EEA's public data store. Clipping to our cities and the coverage gate G2 are done later.
Output: data/maps/urbclim/ (the files as the EEA serves them) and _download_log.json.

Run from the 'City Heat' folder:  python3 code/23_download_urbclim.py
Large files resume where they stopped if the script is run again.
"""
import os, re, json, datetime as dt
import requests
from urllib.parse import urljoin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'maps', 'urbclim')
BASE = 'https://sdi.eea.europa.eu/webdav/datastore/public/eea_r_3035_100_m_uhi-modelling_p_2008-2017_v01_r00/'
FALLBACK = ['UHI_JJA_combined.tif']
RECORD = 'https://sdi.eea.europa.eu/catalogue/srv/api/records/45b703bb-d4f3-4eaa-8b73-13fde2041f01'


def listing():
    try:
        r = requests.get(BASE, timeout=60); r.raise_for_status()
        names = sorted(set(re.findall(r'href="([^"?#]+\.(?:tif|tiff|zip|xml|pdf))"', r.text, flags=re.I)))
        return [n for n in names if not n.startswith('..')]
    except Exception as e:
        print(f'Could not list the folder ({e}); trying the known file name.'); return []


def fetch(url, path):
    done = os.path.getsize(path + '.part') if os.path.exists(path + '.part') else 0
    hdr = {'Range': f'bytes={done}-'} if done else {}
    with requests.get(url, headers=hdr, stream=True, timeout=300) as r:
        if r.status_code == 416: os.replace(path + '.part', path); return
        r.raise_for_status()
        mode = 'ab' if done and r.status_code == 206 else 'wb'
        with open(path + '.part', mode) as o:
            for chunk in r.iter_content(1 << 20): o.write(chunk)
    os.replace(path + '.part', path)


def main():
    os.makedirs(OUT, exist_ok=True)
    names = listing() or FALLBACK; got = []
    print('Files to download:', ', '.join(os.path.basename(n) for n in names))
    for n in names:
        url = urljoin(BASE, n); path = os.path.join(OUT, os.path.basename(n))
        if os.path.exists(path): print(f'  {os.path.basename(n)}: already here'); got.append(os.path.basename(n)); continue
        try:
            fetch(url, path); got.append(os.path.basename(n)); print(f'  {os.path.basename(n)}: {os.path.getsize(path) / 1e6:.1f} MB')
        except Exception as e:
            print(f'  {os.path.basename(n)}: FAILED ({e}). Re-run to resume, or download it by hand from {BASE}')
    json.dump(dict(source=BASE, record=RECORD, files=got, when=dt.datetime.now().isoformat(timespec='seconds')),
              open(os.path.join(OUT, '_download_log.json'), 'w'), indent=1)
    print('UrbClim download finished.' if got else f'Nothing downloaded. Open {RECORD} in a browser and save the raster into {OUT}.')


if __name__ == '__main__':
    main()

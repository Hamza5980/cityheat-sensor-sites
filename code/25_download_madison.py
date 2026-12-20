#!/usr/bin/env python3
"""25_download_madison.py - settings v13, external_test (Madison).

Downloads the newest revision of EDI data package knb-lter-ntl.324 ('WSC - Temperature and relative humidity data
from 150 locations in and around Madison, Wisconsin') through the EDI PASTA interface: its metadata (EML) and every
data file, unchanged. Nothing is opened or analysed here; the audit (gate G3) comes next.
Output: data/external/madison/raw/ and _download_log.json.

Run from the 'City Heat' folder:  python3 code/25_download_madison.py
Run it only after settings v13 is pushed to GitHub (settings v13, timestamp_rule).
"""
import os, re, sys, json, datetime as dt
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'external', 'madison', 'raw')
PASTA = 'https://pasta.lternet.edu/package'
SCOPE, IDENT = 'knb-lter-ntl', '324'
PORTAL = f'https://portal.edirepository.org/nis/mapbrowse?scope={SCOPE}&identifier={IDENT}'
S = requests.Session()
S.headers.update({'User-Agent': 'cityheat-research/1.0 (University of Management and Technology, Lahore; python-requests)',
                  'Accept': 'text/plain, */*'})


def get(url, **kw):
    r = S.get(url, timeout=kw.pop('timeout', 120), **kw)
    if r.status_code != 200:
        print(f'\nEDI answered {r.status_code} for {url}\nIts message: {r.text[:400]}\n')
        sys.exit(f'Stopped. Copy the lines above into the chat. Fallback: open {PORTAL} in a browser, '
                 f'click the download link for the whole package (zip), and save it into {OUT}')
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    txt = get(f'{PASTA}/eml/{SCOPE}/{IDENT}').text
    revs = [int(x) for x in re.findall(r'^\s*(\d+)\s*$', txt, flags=re.M)]
    if not revs:
        print(f'\nEDI did not return a revision list. Its message: {txt[:400]}\n')
        sys.exit(f'Stopped. Copy the lines above into the chat. Fallback: open {PORTAL} in a browser, '
                 f'download the whole package (zip) and save it into {OUT}')
    rev = max(revs); print(f'Newest revision: {SCOPE}.{IDENT}.{rev}')
    eml = get(f'{PASTA}/metadata/eml/{SCOPE}/{IDENT}/{rev}')
    open(os.path.join(OUT, f'{SCOPE}.{IDENT}.{rev}_eml.xml'), 'wb').write(eml.content)
    res = get(f'{PASTA}/eml/{SCOPE}/{IDENT}/{rev}').text.split()
    data_urls = [u for u in res if '/package/data/eml/' in u]; files = []
    print(f'{len(data_urls)} data files')
    for u in data_urls:
        with S.get(u, stream=True, timeout=600) as r:
            r.raise_for_status()
            cd = r.headers.get('Content-Disposition', ''); m = re.search(r'filename="?([^";]+)"?', cd)
            name = m.group(1) if m else u.rstrip('/').split('/')[-1]
            path = os.path.join(OUT, name)
            if os.path.exists(path): print(f'  {name}: already here'); files.append(name); continue
            with open(path + '.part', 'wb') as o:
                for chunk in r.iter_content(1 << 20): o.write(chunk)
        os.replace(path + '.part', path); files.append(name); print(f'  {name}: {os.path.getsize(path) / 1e6:.1f} MB')
    json.dump(dict(package=f'{SCOPE}.{IDENT}.{rev}', doi_page=f'https://portal.edirepository.org/nis/mapbrowse?scope={SCOPE}&identifier={IDENT}&revision={rev}',
                   files=files, when=dt.datetime.now().isoformat(timespec='seconds')), open(os.path.join(OUT, '_download_log.json'), 'w'), indent=1)
    print('Madison download finished.')


if __name__ == '__main__':
    main()

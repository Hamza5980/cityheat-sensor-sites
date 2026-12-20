#!/usr/bin/env python3
"""22_download_appeears.py - settings v13, free maps 'modis_night' and 'ecostress_night'.

Submits NASA AppEEARS area requests (one per city and product), waits for them, and downloads the results.
  MODIS Aqua MYD11A1.061, layers LST_Night_1km and QC_Night, June to August 2003-2024, NetCDF (one file per city)
  ECOSTRESS ECO_L2T_LSTE.002, LST, QC and cloud layers, June to August 2018-2024, GeoTIFF per overpass
    (file names carry the overpass time; the night filter 21:00-06:00 local is applied later, locally)
Areas come from config/download_areas_v13.json (public station coordinates only).
Turku is not requested from ECOSTRESS: it lies north of the space station's coverage.

Needs a free NASA Earthdata login (asked for when the script starts; nothing is stored).
Run from the 'City Heat' folder:
  python3 code/22_download_appeears.py
Leave it running: AppEEARS can take hours. If it stops, run it again: it reuses the submitted
requests (data/maps/appeears/tasks.json) and skips files already downloaded.
"""
import os, sys, json, time, getpass, datetime as dt
import requests
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'maps', 'appeears')
TASKS = os.path.join(OUT, 'tasks.json')
AREAS = json.load(open(os.path.join(ROOT, 'config', 'download_areas_v13.json')))['areas']
API = 'https://appeears.earthdatacloud.nasa.gov/api/'
PRODUCTS = {
    'modis': dict(product='MYD11A1.061', want=['LST_Night_1km', 'QC_Night'], years=[2003, 2024], fmt='netcdf4', skip=[]),
    'ecostress': dict(product='ECO_L2T_LSTE.002', want=['LST', 'QC', 'cloud'], years=[2018, 2024], fmt='geotiff', skip=['Turku']),
}
POLL_S = 120
PARALLEL = 4          # files fetched at the same time (ECOSTRESS bundles hold 1,000-3,000 small files)


CRED = {}          # username and password held in memory only, to renew the token if it expires; never written to disk
HDR = {}


def call(method, url, tries=8, **kw):
    """HTTP call that survives AppEEARS' frequent timeouts and dropped connections: waits 15 s, 30 s, ... up to 5 min"""
    for attempt in range(tries):
        try:
            r = requests.request(method, url, headers=HDR or None, **kw)
            if r.status_code == 401 and CRED and 'login' not in url:
                renew(); continue
            if r.status_code >= 500: raise requests.HTTPError(f'server error {r.status_code}')
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            if attempt == tries - 1: raise
            wait = min(15 * 2 ** attempt, 300)
            print(f'    NASA server did not answer ({type(e).__name__}); trying again in {wait} s', flush=True); time.sleep(wait)


def renew():
    HDR.clear()
    r = call('POST', API + 'login', auth=(CRED['user'], CRED['pw']), timeout=60)
    if r.status_code != 200: sys.exit(f'Login failed ({r.status_code}): {r.text[:300]}')
    HDR['Authorization'] = 'Bearer ' + r.json()['token']


def login():
    CRED['user'] = input('NASA Earthdata username: ').strip(); CRED['pw'] = getpass.getpass('NASA Earthdata password (not shown): ')
    renew(); print('Logged in.', flush=True)
    return HDR


def pick_layers(hdr, key):
    """match the wanted layer names against the product's own layer list, so a renamed layer is caught here"""
    p = PRODUCTS[key]; r = call('GET', API + 'product/' + p['product'], timeout=60); r.raise_for_status()
    have = list(r.json().keys()); chosen = []
    for w in p['want']:
        exact = [h for h in have if h == w]
        loose = [h for h in have if h.lower() == w.lower()] or [h for h in have if h.lower().startswith(w.lower()) and 'err' not in h.lower()]
        hit = exact or loose
        if not hit: sys.exit(f'{p["product"]}: no layer matching {w}. Available: {have}')
        chosen.append(hit[0])
    print(f'{p["product"]}: layers {chosen}', flush=True)
    return chosen


def task_body(key, city, layers):
    p = PRODUCTS[key]; a = AREAS[city]
    ring = [[a['west'], a['south']], [a['east'], a['south']], [a['east'], a['north']], [a['west'], a['north']], [a['west'], a['south']]]
    return {'task_type': 'area', 'task_name': f'cityheat_v13_{key}_{city}',
            'params': {'dates': [{'startDate': '06-01', 'endDate': '08-31', 'recurring': True, 'yearRange': p['years']}],
                       'layers': [{'product': p['product'], 'layer': l} for l in layers],
                       'output': {'format': {'type': p['fmt']}, 'projection': 'geographic'},
                       'geo': {'type': 'FeatureCollection',
                               'features': [{'type': 'Feature', 'properties': {'city': city}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}]}}}


def load_tasks(): return json.load(open(TASKS)) if os.path.exists(TASKS) else {}
def save_tasks(t): json.dump(t, open(TASKS, 'w'), indent=1)


def local_names(files):
    """local file name per bundle entry. AppEEARS bundles can list the same file more than once (ECOSTRESS, 19 Dec:
    Amsterdam 2,993 entries, 1,939 distinct names; 39 repeats checked byte for byte were identical copies). An entry with
    the same name and size as an earlier one is that file again and shares its local name (downloaded once); a same-named
    entry of a different size is kept separately, with its file_id appended."""
    seen, out = {}, []
    for f in files:
        base = os.path.basename(f['file_name']); size = f.get('file_size', -1)
        if base in seen and seen[base] != size:
            stem, ext = os.path.splitext(base); base = f'{stem}__{f["file_id"][:8]}{ext}'
        seen.setdefault(base, size); out.append(base)
    return out


def download_bundle(hdr, name, tid):
    key, city = name.split('/'); dest = os.path.join(OUT, key, city); os.makedirs(dest, exist_ok=True)
    r = call('GET', API + f'bundle/{tid}', timeout=120); r.raise_for_status()
    files = r.json()['files']; got = 0; failed = 0; names = local_names(files)
    json.dump([dict(f, local_name=n) for f, n in zip(files, names)], open(os.path.join(dest, '_bundle_files.json'), 'w'), indent=0)
    todo, queued = [], set()
    for f, n in zip(files, names):
        path = os.path.join(dest, n)
        if n in queued or (os.path.exists(path) and os.path.getsize(path) == f.get('file_size', -1)): continue   # here already, or a repeat
        queued.add(n); todo.append((f, path))

    def fetch(item):
        f, path = item
        for attempt in range(4):
            try:
                with requests.get(API + f'bundle/{tid}/{f["file_id"]}', headers=HDR, stream=True, timeout=300, allow_redirects=True) as d:
                    d.raise_for_status()
                    with open(path + '.part', 'wb') as o:
                        for chunk in d.iter_content(1 << 20): o.write(chunk)
                os.replace(path + '.part', path); return True
            except Exception as e:
                if attempt == 3: print(f'    could not download {f["file_name"]}: {e}', flush=True); return False
                time.sleep(10 * (attempt + 1))

    if todo: print(f'  {name}: downloading {len(todo)} files ({PARALLEL} at a time)', flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        for i, ok in enumerate(ex.map(fetch, todo), 1):
            got += bool(ok); failed += (not ok)
            if i % 200 == 0: print(f'    {name}: {i}/{len(todo)} downloaded', flush=True)
    missing = sum(not (os.path.exists(os.path.join(dest, n)) and os.path.getsize(os.path.join(dest, n)) == f.get('file_size', -1)) for f, n in zip(files, names))
    if failed or missing:
        print(f'  {name}: {missing} of {len(files)} files not yet complete; will try again on the next round', flush=True); return False
    json.dump(dict(task_id=tid, files=len(files), downloaded_now=got, distinct_names=len(set(os.path.basename(f['file_name']) for f in files)),
                   when=dt.datetime.now().isoformat(timespec='seconds')), open(os.path.join(dest, '_bundle_done.json'), 'w'), indent=1)
    print(f'  {name}: {len(files)} entries in bundle ({len(set(names))} distinct files), {got} downloaded now, all present', flush=True)
    return True


def existing_task(task_name):
    try:
        r = call('GET', API + 'task', params={'limit': 500}, timeout=120)
        for t in (r.json() if r.status_code == 200 else []):
            if t.get('task_name') == task_name and t.get('status') not in ('error', 'expired', 'deleted'): return t['task_id']
    except Exception: pass
    return None


def submit(k, c, layers):
    body = task_body(k, c, layers)
    for attempt in range(6):
        try:
            r = requests.post(API + 'task', json=body, headers=HDR, timeout=120)
            if r.status_code == 401: renew(); continue
            if r.status_code in (200, 202): return r.json()['task_id']
            if r.status_code < 500: print(f'  {k}/{c}: submit refused ({r.status_code}) {r.text[:300]}', flush=True); return None
        except (requests.ConnectionError, requests.Timeout):
            pass
        tid = existing_task(body['task_name'])          # the request may have arrived although the answer did not
        if tid: return tid
        wait = min(15 * 2 ** attempt, 300); print(f'    {k}/{c}: no answer from NASA; trying again in {wait} s', flush=True); time.sleep(wait)
    print(f'  {k}/{c}: could not submit now; run the script again later', flush=True); return None


def main():
    os.makedirs(OUT, exist_ok=True); hdr = login(); tasks = load_tasks()
    layers = {k: pick_layers(hdr, k) for k in PRODUCTS}
    for k, p in PRODUCTS.items():
        for c in AREAS:
            name = f'{k}/{c}'
            if c in p['skip'] or name in tasks: continue
            tid = submit(k, c, layers[k])
            if tid: tasks[name] = tid; save_tasks(tasks); print(f'  {name}: submitted', flush=True)
    # a bundle counts as finished only if it was checked file by file against its listing (_bundle_files.json, from 19 Dec);
    # bundles finished by the older check are listed again and any missing entries fetched (files already here are kept)
    done = lambda n: all(os.path.exists(os.path.join(OUT, *n.split('/'), x)) for x in ('_bundle_done.json', '_bundle_files.json'))
    pending = {n: t for n, t in tasks.items() if not done(n)}
    print(f'{len(tasks)} requests on record, {len(pending)} still to download. Checking every {POLL_S // 60} minutes; leave this window open.', flush=True)
    while pending:
        for n, t in list(pending.items()):
            try:
                r = call('GET', API + f'task/{t}', tries=1, timeout=60); r.raise_for_status(); st = r.json().get('status')
            except Exception:
                continue                                   # NASA slow to answer: checked again next round
            if st == 'done':
                try:
                    if download_bundle(hdr, n, t): pending.pop(n)
                except Exception as e:
                    print(f'  {n}: download interrupted ({type(e).__name__}); will try again on the next round', flush=True)
            elif st in ('error', 'expired', 'deleted'):
                print(f'  {n}: AppEEARS says {st}. Remove its line from tasks.json and re-run to resubmit.', flush=True); pending.pop(n)
        if pending:
            nm = sum(n.startswith('modis') for n in pending)
            print(f'{dt.datetime.now():%H:%M} still being prepared by NASA: {nm} MODIS, {len(pending) - nm} ECOSTRESS', flush=True); time.sleep(POLL_S)
    print('AppEEARS downloads finished.')


if __name__ == '__main__':
    main()

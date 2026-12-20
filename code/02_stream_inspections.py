"""Stream the OSHA inspection and emphasis-code files from data.dol.gov without saving the full files.
Keeps inspections opened 2016 or later in NAICS 423, 424, 4541, 492 and 493, then the emphasis
codes of the kept inspections. Run with python3 -I. Run on 2026-12-19."""
import csv, io, sys, zipfile, urllib.request, pathlib, datetime
UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
OUT = pathlib.Path(__file__).resolve().parents[1] / 'data_raw' / 'osha_enforcement'
OUT.mkdir(parents=True, exist_ok=True)
csv.field_size_limit(10**8)

class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers={'User-Agent': UA}))
        self.size = int(r.headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.size + o); return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos, 8 << 20)
        if n <= 0: return 0
        req = urllib.request.Request(self.url, headers={'User-Agent': UA, 'Range': f'bytes={self.pos}-{self.pos+n-1}'})
        d = urllib.request.urlopen(req, timeout=120).read()
        b[:len(d)] = d; self.pos += len(d); return len(d)

def keep_naics(code):
    c = (code or '').strip()
    # 492 keeps couriers (492110) and local messengers (492210); 4541 keeps electronic shopping under NAICS 2012 and 2017.
    return c.startswith(('423', '424', '492', '493', '4541'))

def members(url):
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=8 << 20))
    for info in z.infolist():
        with z.open(info) as f:
            yield from csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig', newline=''))

kept = set(); n = 0
with open(OUT / 'inspections_warehousing_2016on.csv', 'w', newline='') as fo:
    w = None
    for row in members('https://data.dol.gov/data-catalog/OSHA/inspection/OSHA_inspection.zip'):
        n += 1
        if keep_naics(row['NAICS_CODE']) and row['OPEN_DATE'][:4] >= '2016':
            if w is None:
                w = csv.DictWriter(fo, fieldnames=list(row)); w.writeheader()
            w.writerow(row); kept.add(row['ACTIVITY_NR'])
print('inspection rows read', n, 'kept', len(kept), file=sys.stderr)
m = 0
with open(OUT / 'emphasis_codes_kept.csv', 'w', newline='') as fo:
    w = None
    for row in members('https://data.dol.gov/data-catalog/OSHA/emphasis_codes/OSHA_emphasis_codes.zip'):
        if row['ACTIVITY_NR'] in kept:
            if w is None:
                w = csv.DictWriter(fo, fieldnames=list(row)); w.writeheader()
            w.writerow(row); m += 1
print('emphasis rows kept', m, file=sys.stderr)
with open(OUT.parent / 'download_log.tsv', 'a') as lg:
    lg.write(f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\tdata.dol.gov OSHA inspection and emphasis_codes (streamed, filtered)\t{len(kept)} inspections\t{m} emphasis rows\n")

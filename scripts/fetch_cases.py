"""Download the selected cases (about 10 MB each) out of the remote archive, with checksums.

First run: walks the archive's file headers to locate each image and records offsets and
SHA-256 values in data/cases_manifest.json. Later runs use and verify that manifest.
"""
import gzip, hashlib, http.client, json, ssl, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST, KEY = "msd-for-monai.s3-us-west-2.amazonaws.com", "/Task01_BrainTumour.tar"
CTX = ssl.create_default_context()

def connect(): return http.client.HTTPSConnection(HOST, context=CTX, timeout=60)
def read(conn, start, size):
    conn.request("GET", KEY, headers={"Range": f"bytes={start}-{start + size - 1}"})
    r = conn.getresponse(); b = r.read()
    if r.status != 206 or len(b) != size: raise OSError(f"bad response {r.status}, {len(b)} bytes")
    return b

picks = json.loads((ROOT / "data/case_selection.json").read_text())["selected"]
mf = ROOT / "data/cases_manifest.json"
manifest = json.loads(mf.read_text()) if mf.exists() else {}
want = {p["case"] for p in picks} - set(manifest)
pos, conn, found, t = 49664, connect(), {}, time.time()   # header of the first image
while want - set(found):
    h = read(conn, pos, 512); name = h[:100].split(b"\0")[0].decode(); size = int(h[124:135].strip(b"\0 ") or b"0", 8)
    if not name: raise RuntimeError("reached the end of the archive")
    case = name.rsplit("/", 1)[-1][:-7]
    if "/imagesTr/BRATS_" in name and case in want: found[case] = (pos + 512, size)
    pos += 512 + (size + 511) // 512 * 512
print(f"located {len(found)} images in {time.time() - t:.0f}s")

def fetch(p):
    c = p["case"]; m = manifest.get(c) or dict(image=dict(zip(("offset", "size"), found[c])),
                                               label=dict(offset=p["label_offset"], size=p["label_size"]))
    d = ROOT / "data/raw" / c; d.mkdir(parents=True, exist_ok=True); conn = connect()
    for kind, e in m.items():
        b = read(conn, e["offset"], e["size"]); gzip.decompress(b); sha = hashlib.sha256(b).hexdigest()
        if e.setdefault("sha256", sha) != sha: raise RuntimeError(f"checksum mismatch: {c} {kind}")
        (d / f"{kind}.nii.gz").write_bytes(b)
    return c, m
with ThreadPoolExecutor(5) as ex: manifest.update(dict(ex.map(fetch, picks)))
mf.write_text(json.dumps(manifest, indent=2)); print({c: m["image"]["size"] for c, m in manifest.items()})

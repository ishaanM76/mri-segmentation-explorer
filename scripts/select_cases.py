"""Choose five varied cases using ONLY the expert labels, never model output.

Rule (fixed before any prediction was made). Cases are taken in this order, each time
picking the unused case closest to the target; ties go to the earlier case in dataset.json.
  1. large_non_enhancing  90th percentile of non-enhancing volume
  2. no_enhancing         no enhancing voxels; closest to that group's median core volume
  3. large_enhancing      90th percentile of enhancing volume
  4. small_tumor          10th percentile of whole-tumor volume
  5. typical              closest to the median of all three label volumes (log scale)
Percentiles, not extremes, are used so cases are varied but not freak outliers.

Downloads the label section of the archive (about 15 MB) and writes data/case_selection.json.
"""
import gzip, json, urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
START, END = 7593677824, 7608266239   # first label header to end of archive
cache = ROOT / "data/raw/labels_section.bin"
if not cache.exists():
    req = urllib.request.Request(URL, headers={"Range": f"bytes={START}-{END}"})
    cache.write_bytes(urllib.request.urlopen(req).read())
buf, pos, rows = cache.read_bytes(), 0, []
while pos + 512 <= len(buf) and buf[pos]:
    h = buf[pos:pos + 512]; name = h[:100].split(b"\0")[0].decode(); size = int(h[124:135].strip(b"\0 ") or b"0", 8)
    base = name.rsplit("/", 1)[-1]
    if "/labelsTr/BRATS_" in name:
        y = np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(buf[pos + 512:pos + 512 + size])).dataobj)
        n = np.bincount(y.astype(np.uint8).ravel(), minlength=4)
        assert len(n) == 4, name
        rows.append(dict(case=base[:-7], edema=int(n[1]), non_enhancing=int(n[2]), enhancing=int(n[3]),
                         label_offset=START + pos + 512, label_size=size))
    pos += 512 + (size + 511) // 512 * 512
order = [Path(t["label"]).name[:-7] for t in json.loads((ROOT / "data/raw/dataset.json").read_text())["training"]]
rows.sort(key=lambda r: order.index(r["case"]))
assert len(rows) == 484 and {r["case"] for r in rows} == set(order)
ED, NE, EN = (np.array([r[k] for r in rows], float) for k in ("edema", "non_enhancing", "enhancing"))
WT = ED + NE + EN
used = {order.index("BRATS_457")}; picks = []
def pick(why, distance):
    d = np.array(distance, float); d[list(used)] = np.inf
    i = int(d.argmin()); used.add(i)
    picks.append(dict(rows[i], reason=why, whole_tumor=int(WT[i]), non_enhancing_percentile=round(float((NE < NE[i]).mean() * 100)),
                      enhancing_percentile=round(float((EN < EN[i]).mean() * 100)), whole_tumor_percentile=round(float((WT < WT[i]).mean() * 100))))
pick("large_non_enhancing", abs(NE - np.percentile(NE, 90)))
none = EN == 0
pick("no_enhancing", np.where(none, abs(NE - np.median(NE[none])), np.inf))
pick("large_enhancing", abs(EN - np.percentile(EN, 90)))
pick("small_tumor", abs(WT - np.percentile(WT, 10)))
L = np.log1p(np.stack([ED, NE, EN])); pick("typical", np.abs(L - np.median(L, 1, keepdims=True)).sum(0))
out = dict(rule=__doc__, dataset=dict(cases=len(rows), without_enhancing=int(none.sum()),
    median={k: float(np.median(v)) for k, v in dict(edema=ED, non_enhancing=NE, enhancing=EN, whole_tumor=WT).items()}), selected=picks)
(ROOT / "data/case_selection.json").write_text(json.dumps(out, indent=2))
print(out["dataset"]); [print(p) for p in picks]
i = order.index("BRATS_457"); print("BRATS_457 percentiles: NE", (NE < NE[i]).mean(), "ET", (EN < EN[i]).mean(), "WT", (WT < WT[i]).mean())

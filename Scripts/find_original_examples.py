import os, json, numpy as np, pandas as pd, h5py
from PIL import Image
import config

FIG = config.FIGSHARE_MAT_DIR
MS = config.MANUSCRIPT_DIR
m = pd.read_csv("patient_id_map.csv")


def thumb(a, n=96):
    a = np.asarray(a, dtype=np.float32)
    a = (a - a.min()) / (a.max() - a.min() + 1e-09)
    return np.asarray(
        Image.fromarray((a * 255).astype(np.uint8)).resize((n, n), Image.BILINEAR), dtype=np.float32
    ).ravel()


res = {}
for i, lab in ((1, 2), (2, 1), (3, 3)):
    im = Image.open(os.path.join(MS, f"Figure_{i}.png")).convert("L")
    W, H = im.size
    left = im.crop((int(0.006 * W), int(0.058 * H), int(0.325 * W), int(0.98 * H)))
    t0 = thumb(np.asarray(left))
    t0 = (t0 - t0.mean()) / (t0.std() + 1e-09)
    best = (-1, None)
    for fn in m[m.label == lab].file_name:
        with h5py.File(os.path.join(FIG, fn), "r") as f:
            img = np.array(f["cjdata/image"][()], dtype=np.float32).T
        t = thumb(img)
        t = (t - t.mean()) / (t.std() + 1e-09)
        r = float((t * t0).mean())
        if r > best[0]:
            best = (r, fn)
    res[i] = dict(
        file=best[1],
        corr=round(best[0], 4),
        label=lab,
        patient=str(m[m.file_name == best[1]].patient_id.iloc[0]),
    )
    print(i, res[i], flush=True)
json.dump(res, open("Results/dataset_examples_match.json", "w"), indent=1)

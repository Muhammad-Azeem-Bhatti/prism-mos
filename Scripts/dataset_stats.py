import os, numpy as np, pandas as pd, h5py
import config

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = config.FIGSHARE_MAT_DIR
mp = pd.read_csv(os.path.join(EXP, "patient_id_map.csv"))
rows = []
for fn in mp.file_name:
    with h5py.File(os.path.join(FIG, fn), "r") as f:
        m = np.array(f["cjdata/tumorMask"][()], dtype=np.uint8)
    rows.append((fn, int(m.sum()), m.size))
d = pd.DataFrame(rows, columns=["file_name", "area_px", "slice_px"])
d["area_pct"] = 100 * d.area_px / d.slice_px
out = mp.merge(d, on="file_name")
out.to_csv(os.path.join(EXP, "Results", "dataset_stats.csv"), index=False)
print(out.groupby("label").area_pct.describe().round(2))

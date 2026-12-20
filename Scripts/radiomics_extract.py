import os, sys, time, logging, multiprocessing as mp
import numpy as np, pandas as pd, SimpleITK as sitk
from PIL import Image
from radiomics import featureextractor
import config

logging.getLogger("radiomics").setLevel(logging.ERROR)
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(EXP, "Results", "external")
FIG_DIR = config.FIGSHARE_MAT_DIR
BRISC = config.EXTERNAL_ROOT
SETTINGS = {
    "binWidth": 0.2,
    "resampledPixelSpacing": [1, 1],
    "interpolator": "sitkBSpline",
    "verbose": False,
    "sigma": [1.0, 3.0, 5.0],
    "force2D": True,
}
_ext = None


def extractor():
    global _ext
    if _ext is None:
        _ext = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
        _ext.disableAllImageTypes()
        _ext.enableImageTypeByName("Original")
        _ext.enableImageTypeByName("LoG")
    return _ext


def zscore(img):
    img = np.array(img, dtype=np.float32, copy=True)
    s = img.std()
    return (img - img.mean()) / s if s > 0 else img


def rad_features(img, mask):
    img = np.ascontiguousarray(zscore(img))
    mask = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8))
    si, sm = (sitk.GetImageFromArray(img), sitk.GetImageFromArray(mask))
    si.SetSpacing((1.0, 1.0))
    si.SetOrigin((0, 0))
    si.SetDirection((1, 0, 0, 1))
    sm.CopyInformation(si)
    sm = sitk.Cast(sm, sitk.sitkUInt8)
    r = extractor().execute(si, sm)
    return {k: float(v) for k, v in r.items() if not k.startswith("diagnostics")}


def load_figshare(name):
    import h5py

    with h5py.File(os.path.join(FIG_DIR, name), "r") as f:
        return (
            np.array(f["cjdata/image"][()], dtype=np.float32).T,
            np.array(f["cjdata/tumorMask"][()], dtype=np.uint8).T,
            int(f["cjdata/label"][()][0][0]),
        )


def _fig_task(name):
    img, mask, lab = load_figshare(name)
    d = rad_features(img, mask)
    d.update(file_name=name, target_label=lab)
    return d


def load_brisc(row):
    img = np.array(Image.open(row["img"]).convert("L"), dtype=np.float32)
    m = np.array(Image.open(row["msk"]).convert("L")) > 127
    return (img, m.astype(np.uint8))


def _brisc_task(row):
    try:
        img, mask = load_brisc(row)
        if mask.sum() < 10:
            return dict(filename=row["filename"], error="empty/tiny mask")
        d = rad_features(img, mask)
        d.update(filename=row["filename"], target=row["target"])
        return d
    except Exception as e:
        return dict(filename=row["filename"], error=str(e)[:120])


def brisc_rows():
    m = pd.read_csv(os.path.join(BRISC, "brisc_manifest_with_overlap_flag.csv"))
    s = m[(m.task == "segmentation") & ~m.is_mask & ~m.is_figshare_duplicate].copy()
    root = os.path.join(BRISC, "brisc_raw", "brisc2025", "segmentation_task")
    s["img"] = [os.path.join(root, sp, "images", fn) for sp, fn in zip(s.split, s.filename)]
    s["msk"] = [
        os.path.join(root, sp, "masks", os.path.splitext(fn)[0] + ".png")
        for sp, fn in zip(s.split, s.filename)
    ]
    s["target"] = s.tumor_code.map({"me": 1, "gl": 2, "pi": 3})
    return s[["filename", "img", "msk", "target", "split", "plane_code"]].to_dict("records")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == "validate":
        names = sys.argv[2].split(",")
        t0 = time.time()
        rows = [_fig_task(n) for n in names]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "validate_rad.csv"), index=False)
        print(f"validated {len(rows)} slices, {len(rows[0]) - 2} features, {time.time() - t0:.0f}s")
    elif mode == "brisc":
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        rows = brisc_rows()
        print("BRISC clean images:", len(rows), flush=True)
        done, t0 = ([], time.time())
        with mp.Pool(nw) as pool:
            for i, d in enumerate(pool.imap_unordered(_brisc_task, rows, chunksize=4), 1):
                done.append(d)
                if i % 100 == 0:
                    print(f"{i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
                    pd.DataFrame(done).to_csv(
                        os.path.join(OUT, "brisc_radiomic_partial.csv"), index=False
                    )
        df = pd.DataFrame(done)
        err = df[df.get("error").notna()] if "error" in df else df.iloc[0:0]
        df[df.get("error").isna() if "error" in df else slice(None)].to_csv(
            os.path.join(OUT, "brisc_radiomic_features.csv"), index=False
        )
        print("done:", len(df) - len(err), "ok,", len(err), "failed;", f"{time.time() - t0:.0f}s")
        err.to_csv(os.path.join(OUT, "brisc_radiomic_failures.csv"), index=False)

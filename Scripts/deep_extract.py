import os, sys, time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd
import tensorflow as tf, keras
from keras.applications import ResNet50
from keras.applications.resnet import preprocess_input
from PIL import Image
import config

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(EXP, "Results", "external")
FIG_DIR = config.FIGSHARE_MAT_DIR
FIG_CSV = config.RAW_FEATURES_CSV
BRISC = config.EXTERNAL_ROOT


def prep(img):
    img = np.array(img, dtype=np.float32, copy=True)
    s = img.std()
    if s > 0:
        img = (img - img.mean()) / s
    r = (img - img.min()) / (img.max() - img.min() + 1e-05) * 255.0
    t = tf.image.resize(np.expand_dims(r, axis=-1), (224, 224))
    t = tf.repeat(t, 3, axis=-1)
    return t.numpy()


def deep_features(model, imgs, batch=32):
    out = []
    for i in range(0, len(imgs), batch):
        X = np.stack([prep(im) for im in imgs[i : i + batch]])
        out.append(model.predict(preprocess_input(X.copy()), batch_size=batch, verbose=0))
    return np.vstack(out)


def load_figshare(name):
    import h5py

    with h5py.File(os.path.join(FIG_DIR, name), "r") as f:
        return np.array(f["cjdata/image"][()], dtype=np.float32).T


def brisc_rows():
    m = pd.read_csv(os.path.join(BRISC, "brisc_manifest_with_overlap_flag.csv"))
    s = m[(m.task == "segmentation") & ~m.is_mask & ~m.is_figshare_duplicate]
    root = os.path.join(BRISC, "brisc_raw", "brisc2025", "segmentation_task")
    return [(fn, os.path.join(root, sp, "images", fn)) for sp, fn in zip(s.split, s.filename)]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    t0 = time.time()
    model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    print(
        "model ready",
        f"{time.time() - t0:.0f}s | tf",
        tf.__version__,
        "| keras",
        keras.__version__,
        flush=True,
    )
    cols = [f"resnet_{i}" for i in range(2048)]
    if mode == "validate":
        names = sys.argv[2].split(",")
        F = deep_features(model, [load_figshare(n) for n in names])
        old = (
            pd.read_csv(FIG_CSV, usecols=["file_name"] + cols)
            .set_index("file_name")
            .loc[names, cols]
            .to_numpy(np.float64)
        )
        new = F.astype(np.float64)
        r = [np.corrcoef(a, b)[0, 1] for a, b in zip(new, old)]
        mad = np.abs(new - old).max(1)
        rel = np.linalg.norm(new - old, axis=1) / np.linalg.norm(old, axis=1)
        print(f"slices {len(names)} | features {F.shape[1]}")
        print("pearson r per slice  :", np.round(r, 7).tolist())
        print("max |diff| per slice :", np.round(mad, 6).tolist())
        print("relative L2 error    :", np.round(rel, 7).tolist())
        print(
            f"overall: min r {min(r):.7f}, max rel L2 {rel.max():.2e}, max abs diff {mad.max():.2e}, old value range [{old.min():.3f}, {old.max():.3f}]"
        )
    elif mode == "brisc":
        rows = brisc_rows()
        print("BRISC clean images:", len(rows), flush=True)
        feats = []
        names = []
        for i in range(0, len(rows), 128):
            chunk = rows[i : i + 128]
            imgs = [np.array(Image.open(p).convert("L"), dtype=np.float32) for _, p in chunk]
            feats.append(deep_features(model, imgs))
            names += [n for n, _ in chunk]
            print(f"{min(i + 128, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(np.vstack(feats), columns=cols)
        df.insert(0, "filename", names)
        df.to_csv(os.path.join(OUT, "brisc_deep_features.csv"), index=False)
        print("saved", df.shape)

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Scripts"))
import config
from figshare_io import list_image_files, load_sample

BRISC_DIR = os.path.join(config.EXTERNAL_ROOT, "brisc_raw", "brisc2025")

THUMB_SIZE = 32
OVERLAP_THRESHOLD = 0.88


def figshare_thumbnails():
    files = list_image_files()
    thumbs = []
    for fname in files:
        fp = os.path.join(config.FIGSHARE_MAT_DIR, fname)
        img, mask, label, patient_id = load_sample(fp)
        im = Image.fromarray(np.clip(img, 0, None).astype(np.float32))
        im = im.resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float64)
        arr = (arr - arr.mean()) / (arr.std() + 1e-08)
        thumbs.append(arr.ravel())
    return (np.array(thumbs), files)


def brisc_thumbnails(m):
    thumbs, shas = ([], [])
    for _, row in m.iterrows():
        fp = os.path.join(BRISC_DIR, row["relative_path"].replace("\\", os.sep))
        im = Image.open(fp).convert("L").resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float64)
        arr = (arr - arr.mean()) / (arr.std() + 1e-08)
        thumbs.append(arr.ravel())
        shas.append(row["sha256"])
    return (np.array(thumbs), shas)


def main():
    m = pd.read_csv(os.path.join(BRISC_DIR, "manifest.csv"))
    cls_m = (
        m[(m["task"] == "classification") & (m["is_mask"] == False)]
        .drop_duplicates("sha256")
        .reset_index(drop=True)
    )
    print("Building Figshare thumbnails...")
    fig_thumbs, fig_names = figshare_thumbnails()
    print(f"  {len(fig_names)} Figshare images")
    print("Building BRISC (classification, unique) thumbnails...")
    brisc_thumbs, brisc_shas = brisc_thumbnails(cls_m)
    print(f"  {len(brisc_shas)} unique BRISC images")
    fig_norm = fig_thumbs / (np.linalg.norm(fig_thumbs, axis=1, keepdims=True) + 1e-08)
    brisc_norm = brisc_thumbs / (np.linalg.norm(brisc_thumbs, axis=1, keepdims=True) + 1e-08)
    sim = fig_norm @ brisc_norm.T
    max_sim_per_brisc = sim.max(axis=0)
    contaminated_mask = max_sim_per_brisc >= OVERLAP_THRESHOLD
    contaminated_shas = set(np.array(brisc_shas)[contaminated_mask])
    n_total = len(brisc_shas)
    n_contaminated = contaminated_mask.sum()
    print(
        f"\nAt threshold={OVERLAP_THRESHOLD}: {n_contaminated}/{n_total} ({100 * n_contaminated / n_total:.1f}%) BRISC classification images flagged as Figshare duplicates"
    )
    m["is_figshare_duplicate"] = m["sha256"].isin(contaminated_shas)
    linked_sha = dict(zip(m[m["is_mask"] == False]["filename"], m[m["is_mask"] == False]["sha256"]))

    def mask_contaminated(row):
        if not row["is_mask"]:
            return row["is_figshare_duplicate"]
        linked_fn = row["linked_image"]
        if pd.isna(linked_fn):
            return False
        sha = linked_sha.get(linked_fn)
        return sha in contaminated_shas if sha else False

    m["is_figshare_duplicate"] = m.apply(mask_contaminated, axis=1)
    out_manifest_path = os.path.join(config.EXTERNAL_ROOT, "brisc_manifest_with_overlap_flag.csv")
    m.to_csv(out_manifest_path, index=False)
    print("\n--- Clean (non-duplicate) counts per task/split ---")
    summary = (
        m[m["is_mask"] == False]
        .groupby(["task", "split", "tumor_label"])["is_figshare_duplicate"]
        .agg(total="count", contaminated="sum")
    )
    summary["clean"] = summary["total"] - summary["contaminated"]
    print(summary.to_string())
    clean_classification = m[(m["task"] == "classification") & ~m["is_figshare_duplicate"]]
    clean_segmentation_images = m[
        (m["task"] == "segmentation") & (m["is_mask"] == False) & ~m["is_figshare_duplicate"]
    ]
    print(f"\nTotal clean classification images: {len(clean_classification)}")
    print(f"Total clean segmentation images (with masks): {len(clean_segmentation_images)}")
    print(f"\nSaved full flagged manifest to {out_manifest_path}")


if __name__ == "__main__":
    main()

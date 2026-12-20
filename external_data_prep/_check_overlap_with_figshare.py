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


def figshare_thumbnails():
    files = list_image_files()
    thumbs, names = ([], [])
    for fname in files:
        fp = os.path.join(config.FIGSHARE_MAT_DIR, fname)
        img, mask, label, patient_id = load_sample(fp)
        im = Image.fromarray(np.clip(img, 0, None).astype(np.float32))
        im = im.resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float64)
        arr = (arr - arr.mean()) / (arr.std() + 1e-08)
        thumbs.append(arr.ravel())
        names.append(os.path.basename(fp))
    return (np.array(thumbs), names)


def brisc_thumbnails():
    m = pd.read_csv(os.path.join(BRISC_DIR, "manifest.csv"))
    m = m[(m["task"] == "classification") & (m["is_mask"] == False)].drop_duplicates("sha256")
    thumbs, names = ([], [])
    for _, row in m.iterrows():
        fp = os.path.join(BRISC_DIR, row["relative_path"].replace("\\", os.sep))
        im = Image.open(fp).convert("L").resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float64)
        arr = (arr - arr.mean()) / (arr.std() + 1e-08)
        thumbs.append(arr.ravel())
        names.append(row["filename"])
    return (np.array(thumbs), names)


def main():
    print("Building Figshare thumbnails...")
    fig_thumbs, fig_names = figshare_thumbnails()
    print(f"  {len(fig_names)} Figshare images")
    print("Building BRISC thumbnails...")
    brisc_thumbs, brisc_names = brisc_thumbnails()
    print(f"  {len(brisc_names)} BRISC classification images")
    fig_norm = fig_thumbs / (np.linalg.norm(fig_thumbs, axis=1, keepdims=True) + 1e-08)
    brisc_norm = brisc_thumbs / (np.linalg.norm(brisc_thumbs, axis=1, keepdims=True) + 1e-08)
    sim = fig_norm @ brisc_norm.T
    best_idx = np.argmax(sim, axis=1)
    best_sim = sim[np.arange(len(fig_names)), best_idx]
    result_df = pd.DataFrame(
        {
            "figshare_file": fig_names,
            "best_brisc_match": [brisc_names[i] for i in best_idx],
            "cosine_similarity": best_sim,
        }
    ).sort_values("cosine_similarity", ascending=False)
    result_df.to_csv(
        os.path.join(config.EXTERNAL_ROOT, "figshare_brisc_overlap_check.csv"), index=False
    )
    print(f"\nTop 15 most similar Figshare-BRISC pairs:")
    print(result_df.head(15).to_string(index=False))
    print(
        f"\nSimilarity distribution: mean={best_sim.mean():.4f}, median={np.median(best_sim):.4f}, max={best_sim.max():.4f}"
    )
    for thresh in [0.999, 0.99, 0.95, 0.9]:
        n = (best_sim >= thresh).sum()
        print(f"  >= {thresh}: {n} Figshare images ({100 * n / len(fig_names):.2f}%)")
    print(f"\nSaved full results to figshare_brisc_overlap_check.csv")


if __name__ == "__main__":
    main()

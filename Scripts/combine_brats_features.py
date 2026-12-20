import os

import pandas as pd

import config


def main():
    folder = os.path.dirname(config.BRATS_FEATURES_CSV)
    glioma = pd.read_csv(os.path.join(folder, "brats_glioma_hybrid_features.csv"))
    meningioma = pd.read_csv(os.path.join(folder, "brats_meningioma_hybrid_features.csv"))
    combined = pd.concat([glioma, meningioma], ignore_index=True)
    combined.to_csv(config.BRATS_FEATURES_CSV, index=False)
    print(
        f"{len(glioma)} glioma + {len(meningioma)} meningioma patients -> "
        f"{config.BRATS_FEATURES_CSV}"
    )


if __name__ == "__main__":
    main()

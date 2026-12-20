import argparse
import os

import pandas as pd

import config
from figshare_io import list_image_files, read_record


def build_map():
    names = sorted(list_image_files(), key=str)
    rows = []
    for index, name in enumerate(names):
        _, _, label, patient_id = read_record(os.path.join(config.FIGSHARE_MAT_DIR, name))
        rows.append(
            {"row_index": index, "file_name": name, "patient_id": patient_id, "label": label}
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(config.PROJECT_ROOT / "patient_id_map.csv"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    table = build_map()
    if args.check:
        existing = pd.read_csv(args.output, dtype=str)
        rebuilt = table.astype(str)
        identical = existing.equals(rebuilt)
        print("identical to existing file:", identical)
        return
    table.to_csv(args.output, index=False)
    print(f"{len(table)} slices, {table.patient_id.nunique()} patients -> {args.output}")


if __name__ == "__main__":
    main()

import os

import h5py
import numpy as np
import scipy.io

import config


def list_image_files(directory=None):
    directory = directory or config.FIGSHARE_MAT_DIR
    names = [
        name
        for name in os.listdir(directory)
        if name.endswith(".mat") and os.path.splitext(name)[0].isdigit()
    ]
    return sorted(names, key=lambda name: int(os.path.splitext(name)[0]))


def decode_pid(raw):
    values = np.array(raw).flatten()
    if values.dtype.kind in ("U", "S"):
        return "".join(str(v) for v in values)
    return "".join(chr(int(v)) for v in values)


def read_record(file_path):
    try:
        with h5py.File(file_path, "r") as handle:
            image = handle["cjdata/image"][()]
            mask = handle["cjdata/tumorMask"][()]
            label = int(handle["cjdata/label"][()][0][0])
            patient_id = decode_pid(handle["cjdata/PID"][()])
    except OSError:
        record = scipy.io.loadmat(file_path)["cjdata"][0, 0]
        image, mask = record["image"], record["tumorMask"]
        label, patient_id = int(record["label"]), decode_pid(record["PID"])
    return image, mask, label, patient_id


def load_sample(file_path):
    image, mask, label, patient_id = read_record(file_path)
    image = np.array(image, dtype=np.float32, copy=True).T
    mask = np.array(mask, dtype=np.uint8, copy=True).T
    std = np.std(image)
    if std > 0:
        image = (image - np.mean(image)) / std
    return np.ascontiguousarray(image), np.ascontiguousarray(mask), label, patient_id

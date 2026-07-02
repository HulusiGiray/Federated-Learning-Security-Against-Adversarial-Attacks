import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from generate_NBaIoT import generate_dataset

DEVICE_ORDER = [
    "Danmini_Doorbell",
    "Ecobee_Thermostat",
    "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor",
    "Provision_PT_737E_Security_Camera",
    "Provision_PT_838_Security_Camera",
    "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera",
    "SimpleHome_XCS7_1003_WHT_Security_Camera",
]

def ensure_attack_csvs(device_dir):
    for family_name in ("gafgyt_attacks", "mirai_attacks"):
        archive_path = device_dir / f"{family_name}.rar"
        extract_dir = device_dir / family_name
        if archive_path.exists() and not extract_dir.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["tar", "-xf", str(archive_path), "-C", str(extract_dir)],
                check=True,
            )

def load_single_client_npz(npz_path):
    with np.load(npz_path, allow_pickle=True) as data:
        return data["data"].tolist()

def build_statistic(labels):
    label_array = np.asarray(labels, dtype=np.int64)
    return [(int(label), int(np.sum(label_array == label))) for label in np.unique(label_array)]

def prepare_single_device_dataset(raw_root, output_root, device_name, max_rows_per_csv):
    device_dir = raw_root / device_name
    ensure_attack_csvs(device_dir)

    output_dir = output_root / f"NBaIoT_{device_name}_single"
    if output_dir.exists():
        shutil.rmtree(output_dir)

    generate_dataset(
        raw_device_dir=str(device_dir),
        output_dir=str(output_dir),
        num_clients=1,
        niid=False,
        balance=True,
        partition=None,
        label_mode="binary",
        class_per_client=2,
        max_rows_per_csv=max_rows_per_csv,
    )

    return output_dir

def combine_into_heterogeneous_dataset(single_device_dirs, output_dir):
    if output_dir.exists():
        shutil.rmtree(output_dir)

    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    statistic = []
    client_device_map = {}

    for client_idx, (device_name, device_dir) in enumerate(single_device_dirs):
        train_npz = device_dir / "train" / "0.npz"
        test_npz = device_dir / "test" / "0.npz"

        shutil.copyfile(train_npz, train_dir / f"{client_idx}.npz")
        shutil.copyfile(test_npz, test_dir / f"{client_idx}.npz")

        train_data = load_single_client_npz(train_npz)
        statistic.append(build_statistic(train_data["y"]))
        client_device_map[str(client_idx)] = device_name

    config = {
        "num_clients": len(single_device_dirs),
        "num_classes": 2,
        "non_iid": True,
        "balance": True,
        "partition": "device_heterogeneous",
        "Size of samples for labels in clients": statistic,
        "client_device_map": client_device_map,
        "description": "Each client corresponds to a different N-BaIoT device.",
    }

    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    with open(output_dir / "device_mapping.json", "w", encoding="utf-8") as handle:
        json.dump(client_device_map, handle, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw_root",
        type=str,
        required=True,
        help="N-BaIoT ham veri kok dizini",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="NBaIoT_Heterogeneous_9",
        help="Birlesik heterojen dataset klasor adi",
    )
    parser.add_argument(
        "--max_rows_per_csv",
        type=int,
        default=10000,
        help="Her CSV dosyasindan alinacak maksimum satir sayisi",
    )
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(".")
    single_device_dirs = []

    for device_name in DEVICE_ORDER:
        print(f"Hazirlaniyor: {device_name}")
        device_output_dir = prepare_single_device_dataset(
            raw_root=raw_root,
            output_root=output_root,
            device_name=device_name,
            max_rows_per_csv=args.max_rows_per_csv,
        )
        single_device_dirs.append((device_name, device_output_dir))

    hetero_output_dir = output_root / args.output_name
    combine_into_heterogeneous_dataset(single_device_dirs, hetero_output_dir)
    print(f"Heterojen dataset hazir: {hetero_output_dir}")

if __name__ == "__main__":
    main()

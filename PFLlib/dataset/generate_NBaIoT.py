import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from utils.dataset_utils import check, save_file, separate_data, split_data

random.seed(1)
np.random.seed(1)

ATTACK_FOLDERS = {
    "gafgyt_attacks": "gafgyt",
    "mirai_attacks": "mirai",
}

class NBaIoTDataset(Dataset):
    """PFLlib'in beklediği tensor ciftlerini donen basit tabular dataset."""

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def infer_label(file_path, label_mode):
    parent_name = file_path.parent.name
    stem_name = file_path.stem.lower()

    if stem_name == "benign_traffic":
        return "benign"

    if label_mode == "binary":
        return "attack"

    if label_mode == "family":
        return ATTACK_FOLDERS.get(parent_name, parent_name)

    if label_mode == "multiclass":
        family_name = ATTACK_FOLDERS.get(parent_name, parent_name)
        return f"{family_name}_{stem_name}"

    raise ValueError(f"Desteklenmeyen label_mode: {label_mode}")

def discover_csv_files(device_dir):
    csv_files = sorted(Path(device_dir).rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"CSV dosyasi bulunamadi: {device_dir}")
    return csv_files

def load_nbaiot_device(device_dir, label_mode="binary", max_rows_per_csv=None):
    csv_files = discover_csv_files(device_dir)

    feature_blocks = []
    label_blocks = []
    label_to_id = {}
    feature_names = None

    for csv_path in csv_files:
        label_name = infer_label(csv_path, label_mode)
        if label_name not in label_to_id:
            label_to_id[label_name] = len(label_to_id)

        frame = pd.read_csv(csv_path, nrows=max_rows_per_csv)
        if feature_names is None:
            feature_names = frame.columns.tolist()

        numeric_frame = frame.apply(pd.to_numeric, errors="coerce")
        numeric_frame = numeric_frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        features = numeric_frame.to_numpy(dtype=np.float32)
        labels = np.full(shape=(len(features),), fill_value=label_to_id[label_name], dtype=np.int64)

        feature_blocks.append(features)
        label_blocks.append(labels)
        print(f"Yuklendi: {csv_path.name:<20} label={label_name:<15} satir={len(features)}")

    X = np.concatenate(feature_blocks, axis=0)
    y = np.concatenate(label_blocks, axis=0)
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    print(f"Toplam ornek sayisi: {len(y)}")
    print(f"Toplam ozellik sayisi: {X.shape[1]}")
    print(f"Label haritasi: {json.dumps(id_to_label, indent=2)}")

    return X, y, feature_names, id_to_label

def normalize_client_splits(train_data, test_data):
    scaler = StandardScaler()
    stacked_train = np.concatenate([client_data["x"] for client_data in train_data], axis=0)
    scaler.fit(stacked_train)

    for client_data in train_data:
        client_data["x"] = scaler.transform(client_data["x"]).astype(np.float32)
        client_data["y"] = np.asarray(client_data["y"], dtype=np.int64)

    for client_data in test_data:
        client_data["x"] = scaler.transform(client_data["x"]).astype(np.float32)
        client_data["y"] = np.asarray(client_data["y"], dtype=np.int64)

    return scaler

def save_metadata(output_dir, feature_names, label_map, scaler):
    metadata = {
        "feature_names": feature_names,
        "label_map": label_map,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }

    metadata_path = Path(output_dir) / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

def build_preview_dataset(train_data):
    merged_x = np.concatenate([client_data["x"] for client_data in train_data], axis=0)
    merged_y = np.concatenate([client_data["y"] for client_data in train_data], axis=0)
    return NBaIoTDataset(merged_x, merged_y)

def generate_dataset(
    raw_device_dir,
    output_dir,
    num_clients,
    niid,
    balance,
    partition,
    label_mode,
    class_per_client,
    max_rows_per_csv=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = str(output_dir / "config.json")
    train_path = str(output_dir / "train") + "/"
    test_path = str(output_dir / "test") + "/"

    if check(config_path, train_path, test_path, num_clients, niid, balance, partition):
        return

    X, y, feature_names, label_map = load_nbaiot_device(
        raw_device_dir,
        label_mode=label_mode,
        max_rows_per_csv=max_rows_per_csv,
    )

    num_classes = len(np.unique(y))
    print(f"Sinif sayisi: {num_classes}")

    X_clients, y_clients, statistic = separate_data(
        (X, y),
        num_clients=num_clients,
        num_classes=num_classes,
        niid=niid,
        balance=balance,
        partition=partition,
        class_per_client=class_per_client,
    )
    train_data, test_data = split_data(X_clients, y_clients)
    scaler = normalize_client_splits(train_data, test_data)

    save_file(
        config_path,
        train_path,
        test_path,
        train_data,
        test_data,
        num_clients,
        num_classes,
        statistic,
        niid,
        balance,
        partition,
    )
    save_metadata(output_dir, feature_names, label_map, scaler)

    preview_dataset = build_preview_dataset(train_data)
    sample_x, sample_y = preview_dataset[0]
    print(f"Ornek tensor sekli: {tuple(sample_x.shape)}, label={sample_y.item()}")
    print(f"Dataset hazir: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("iid_mode", choices=["iid", "noniid"])
    parser.add_argument("balance_mode", choices=["balance", "unbalance"])
    parser.add_argument("partition", help="pat | dir | exdir | -")
    parser.add_argument("--device_name", type=str, default="Danmini_Doorbell")
    parser.add_argument("--label_mode", choices=["binary", "family", "multiclass"], default="binary")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--class_per_client", type=int, default=2)
    parser.add_argument("--max_rows_per_csv", type=int, default=None)
    parser.add_argument(
        "--raw_root",
        type=str,
        default="../data/n_baiot",
        help="Ham CSV kok dizini. Varsayilan: ../data/n_baiot",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Olusacak PFLlib dataset klasor adi. Bos birakilirsa otomatik uretilir.",
    )
    args = parser.parse_args()

    niid = args.iid_mode == "noniid"
    balance = args.balance_mode == "balance"
    partition = None if args.partition == "-" else args.partition

    raw_device_dir = Path(args.raw_root) / args.device_name
    output_name = args.output_name or f"NBaIoT_{args.device_name}"
    output_dir = Path(output_name)

    generate_dataset(
        raw_device_dir=str(raw_device_dir),
        output_dir=str(output_dir),
        num_clients=args.num_clients,
        niid=niid,
        balance=balance,
        partition=partition,
        label_mode=args.label_mode,
        class_per_client=args.class_per_client,
        max_rows_per_csv=args.max_rows_per_csv,
    )

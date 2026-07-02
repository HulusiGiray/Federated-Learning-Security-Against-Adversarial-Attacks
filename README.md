# Federated Learning Security Against Adversarial Attacks

Capstone project — Istanbul Kultur University, Computer Engineering.

**Students:** Hulusi Can GÜZEL (2000004677), Mert ÖZCAN (2200004784), Mehmet KÖŞETAŞ (2100005201)  
**Advisor:** Assis. Prof. Dr. Öznur ŞENGEL

## Overview

Federated Learning (FL) based IoT intrusion detection on the N-BaIoT dataset with defense against poisoning-based adversarial attacks.

**Contributions:**
- Hardware-aware device clustering (cameras / doorbells / sensors)
- Penalty-augmented trust score
- Two-strike client isolation
- FedAvg + NBaIoTDNN (9 heterogeneous clients)

**Tested attack scenarios:**
- Single attacker (label flipping)
- Multiple attackers (3-client collusion)
- Partial poisoning rate (10%, 50%, 100%)
- Stealth attack / gradient scaling (3×, 5×, 9×)

## Requirements

- Python 3.11+ (3.14 tested locally)
- PyTorch, NumPy, pandas, scikit-learn, scipy, h5py, matplotlib

Or use conda: `PFLlib/env_cuda_latest.yaml`

## Quick start

```bash
cd PFLlib/system

python main.py -data NBaIoT_Heterogeneous_9 -m NBaIoTDNN -nc 9 -ncl 2 -gr 5 -ls 2 -dev cpu -algo FedAvg --malicious_count 1 --attack_type label_flipping --neighbor_check True --trust_score_threshold 0.45 --log_detection_details True
```

## Dataset

Dataset files (`.npz`) are not included due to size. Generate or prepare data using scripts under `PFLlib/dataset/`:
- `generate_NBaIoT.py`
- `prepare_nbaiot_hetero.py`

## Project structure

```
PFLlib/
  system/main.py              # Entry point
  system/flcore/              # FedAvg + trust defense (client/server)
  system/flcore/trainmodel/   # NBaIoTDNN and models
  dataset/                    # Data prep scripts + configs
```

## Based on

[PFLlib](https://github.com/TMLP-Team/PFLlib) — Federated Learning library (FedAvg backbone).

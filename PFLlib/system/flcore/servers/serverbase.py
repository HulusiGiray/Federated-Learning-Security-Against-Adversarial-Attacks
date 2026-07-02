import torch
import torch.nn as nn
import os
import json
import numpy as np
import h5py
import copy
import time
import random
import torch.nn.functional as F
from utils.data_utils import read_client_data
from utils.dlg import DLG

class UpdateAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32):
        super().__init__()
        hidden_dim = min(hidden_dim, max(8, input_dim // 2))
        latent_dim = min(latent_dim, max(4, hidden_dim // 2))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction

class Server(object):
    def __init__(self, args, times):

        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.few_shot = args.few_shot
        self.algorithm = args.algorithm
        self.time_select = args.time_select
        self.goal = args.goal
        self.time_threthold = args.time_threthold
        self.save_folder_name = args.save_folder_name
        self.top_cnt = args.top_cnt
        self.auto_break = args.auto_break

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []

        self.rs_test_acc = []
        self.rs_test_auc = []
        self.rs_train_loss = []

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate
        self.malicious_ratio = args.malicious_ratio
        self.malicious_count = args.malicious_count
        self.attack_type = args.attack_type
        self.label_flipping_count = args.label_flipping_count
        self.gradient_scaling_count = args.gradient_scaling_count
        self.malicious_client_ids, self.client_attack_map = self.select_malicious_clients()
        self.defense = args.defense
        self.learning_based_defense = args.learning_based_defense
        self.neighbor_check = args.neighbor_check
        self.neighbor_count = args.neighbor_count
        self.unknown_anomaly_detection = args.unknown_anomaly_detection
        self.trust_score_threshold = args.trust_score_threshold
        self.trust_eval_batches = args.trust_eval_batches
        self.ae_hidden_dim = args.ae_hidden_dim
        self.ae_latent_dim = args.ae_latent_dim
        self.ae_epochs = args.ae_epochs
        self.ae_lr = args.ae_lr
        self.ae_threshold_std = args.ae_threshold_std
        self.log_detection_details = args.log_detection_details

        self.dlg_eval = args.dlg_eval
        self.dlg_gap = args.dlg_gap
        self.batch_num_per_client = args.batch_num_per_client
        self.last_neighbor_flags = []
        self.last_unknown_anomaly_flags = []
        self.last_trust_scores = {}
        self.last_trust_details = {}
        self.client_strikes = getattr(self, 'client_strikes', {})
        self.last_learning_defense_flags = []
        self.last_detection_reasons = {}
        self.round_detection_logs = []
        self.normal_update_buffer = []
        self.max_normal_buffer = 64
        self.update_autoencoder = None
        self.update_vector_dim = None

        self.num_new_clients = args.num_new_clients
        self.new_clients = []
        self.eval_new_clients = False
        self.fine_tuning_epoch_new = args.fine_tuning_epoch_new

    def set_clients(self, clientObj):
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args,
                            id=i,
                            train_samples=len(train_data),
                            test_samples=len(test_data),
                            train_slow=train_slow,
                            send_slow=send_slow,
                            is_malicious=(i in self.malicious_client_ids),
                            attack_type=self.client_attack_map.get(i, "none"))
            self.clients.append(client)

    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(
            self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(
            self.send_slow_rate)

    def select_malicious_clients(self):
        if self.malicious_count > 0:
            malicious_count = self.malicious_count
        else:
            malicious_count = int(self.num_clients * self.malicious_ratio)
        if malicious_count <= 0:
            return set(), {}

        rng = np.random.default_rng(0)
        malicious_ids = rng.choice(self.num_clients, malicious_count, replace=False).tolist()

        attack_map = {}

        if self.label_flipping_count + self.gradient_scaling_count > 0:
            if self.label_flipping_count + self.gradient_scaling_count != malicious_count:
                raise ValueError("label_flipping_count + gradient_scaling_count, malicious_count ile esit olmali.")

            for client_id in malicious_ids[:self.label_flipping_count]:
                attack_map[client_id] = "label_flipping"
            for client_id in malicious_ids[self.label_flipping_count:self.label_flipping_count + self.gradient_scaling_count]:
                attack_map[client_id] = "gradient_scaling"
        else:
            for client_id in malicious_ids:
                attack_map[client_id] = self.attack_type

        print(f"Malicious clients: {sorted(malicious_ids)}")
        print(f"Client attack map: {attack_map}")
        return set(malicious_ids), attack_map

    def select_clients(self):
        if self.random_join_ratio:
            self.current_num_join_clients = np.random.choice(range(self.num_join_clients, self.num_clients+1), 1, replace=False)[0]
        else:
            self.current_num_join_clients = self.num_join_clients
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))

        return selected_clients

    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()

            client.set_parameters(self.global_model)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        self.last_neighbor_flags = []
        self.last_unknown_anomaly_flags = []
        self.last_trust_scores = {}
        self.last_trust_details = {}
        self.client_strikes = getattr(self, 'client_strikes', {})
        self.last_learning_defense_flags = []
        self.last_detection_reasons = {}
        tot_samples = 0
        for client in active_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                        client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.get_upload_model(self.global_model))

        if self.neighbor_check and len(active_clients) > 2:
            self.apply_neighbor_check(active_clients)

            kept_ids = []
            kept_weights = []
            kept_models = []
            isolated_clients = []
            warning_clients = []

            for cid, w, m in zip(self.uploaded_ids, self.uploaded_weights, self.uploaded_models):
                trust = self.last_trust_scores.get(cid, 0.5)
                if trust < self.trust_score_threshold:
                    self.client_strikes[cid] = self.client_strikes.get(cid, 0) + 1
                    if self.client_strikes[cid] >= 2:
                        isolated_clients.append(cid)
                    else:
                        warning_clients.append(cid)
                        kept_ids.append(cid)
                        kept_weights.append(w)
                        kept_models.append(m)
                else:
                    if cid in self.client_strikes and self.client_strikes[cid] > 0:
                        self.client_strikes[cid] = 0
                    kept_ids.append(cid)
                    kept_weights.append(w)
                    kept_models.append(m)

            if warning_clients:
                print(f"Warning (1st Strike): Clients {warning_clients} flagged for low trust score. Model accepted this round.")
            if isolated_clients:
                print(f"Isolated (2nd Strike+): Clients {isolated_clients} dropped due to consecutive low trust scores.")

            self.uploaded_ids = kept_ids
            self.uploaded_weights = kept_weights
            self.uploaded_models = kept_models

        if self.unknown_anomaly_detection and len(self.uploaded_models) > 2:
            self.detect_unknown_anomalies()

        if self.defense and len(self.uploaded_models) > 2:
            if self.learning_based_defense:
                self.apply_learning_based_defense()
            else:
                self.apply_cosine_similarity_defense()

        tot_samples = sum(self.uploaded_weights)
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()

        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def add_parameters(self, w, client_model):
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def get_update_vector(self, client_model):
        update_chunks = []
        with torch.no_grad():
            for global_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
                update_chunks.append((client_param.data - global_param.data).detach().cpu().flatten())
        return torch.cat(update_chunks)

    def compute_similarity_scores(self, update_vectors):
        similarity_scores = []
        for idx, update_vector in enumerate(update_vectors):
            other_vectors = [vec for vec_idx, vec in enumerate(update_vectors) if vec_idx != idx]
            if not other_vectors:
                similarity_scores.append(1.0)
                continue

            mean_other_vector = torch.stack(other_vectors).mean(dim=0)
            if torch.norm(update_vector) == 0 or torch.norm(mean_other_vector) == 0:
                similarity_scores.append(1.0)
                continue

            similarity = F.cosine_similarity(
                update_vector.unsqueeze(0),
                mean_other_vector.unsqueeze(0),
                dim=1
            ).item()
            similarity_scores.append(similarity)

        return np.array(similarity_scores, dtype=float)

    def initialize_update_autoencoder(self, input_dim):
        if self.update_autoencoder is not None and self.update_vector_dim == input_dim:
            return

        self.update_vector_dim = input_dim
        self.update_autoencoder = UpdateAutoEncoder(
            input_dim=input_dim,
            hidden_dim=self.ae_hidden_dim,
            latent_dim=self.ae_latent_dim,
        ).to(self.device)

    def train_update_autoencoder(self, reference_vectors):
        if not reference_vectors:
            return

        stacked = torch.stack([vec.to(self.device) for vec in reference_vectors])
        self.initialize_update_autoencoder(stacked.shape[1])
        self.update_autoencoder.train()

        optimizer = torch.optim.Adam(self.update_autoencoder.parameters(), lr=self.ae_lr)
        loss_fn = nn.MSELoss()

        for _ in range(self.ae_epochs):
            optimizer.zero_grad()
            reconstruction = self.update_autoencoder(stacked)
            loss = loss_fn(reconstruction, stacked)
            loss.backward()
            optimizer.step()

    def compute_reconstruction_errors(self, update_vectors):
        if not update_vectors:
            return np.array([], dtype=float)

        self.initialize_update_autoencoder(update_vectors[0].numel())
        self.update_autoencoder.eval()
        with torch.no_grad():
            stacked = torch.stack([vec.to(self.device) for vec in update_vectors])
            reconstruction = self.update_autoencoder(stacked)
            errors = torch.mean((reconstruction - stacked) ** 2, dim=1)
        return errors.detach().cpu().numpy().astype(float)

    def update_normal_reference_buffer(self, reference_vectors):
        for vector in reference_vectors:
            self.normal_update_buffer.append(vector.detach().cpu().clone())
        if len(self.normal_update_buffer) > self.max_normal_buffer:
            self.normal_update_buffer = self.normal_update_buffer[-self.max_normal_buffer:]

    def select_reference_update_indices(self, similarity_scores, update_norms, trust_scores):
        if len(similarity_scores) <= 2:
            return list(range(len(similarity_scores)))

        norm_mean = float(np.mean(update_norms))
        norm_std = float(np.std(update_norms)) + 1e-12
        trust_scores = np.asarray(trust_scores, dtype=float)

        ranking = []
        for idx, (cosine_score, norm_value, trust_score) in enumerate(zip(similarity_scores, update_norms, trust_scores)):
            norm_z = abs(norm_value - norm_mean) / norm_std
            neighbor_penalty = 0.25 if self.uploaded_ids[idx] in self.last_neighbor_flags else 0.0
            score = cosine_score + trust_score - 0.15 * norm_z - neighbor_penalty
            ranking.append((score, idx))

        selected_count = max(2, int(np.ceil(len(similarity_scores) * 0.5)))
        ranking.sort(reverse=True)
        return sorted(idx for _, idx in ranking[:selected_count])

    def apply_neighbor_check(self, active_clients):
        client_lookup = {client.id: client for client in active_clients}
        update_map = {
            client_id: self.get_update_vector(model)
            for client_id, model in zip(self.uploaded_ids, self.uploaded_models)
        }
        model_map = {
            client_id: model
            for client_id, model in zip(self.uploaded_ids, self.uploaded_models)
        }
        flagged_ids = set()
        trust_scores = {}
        trust_details = {}
        rng = np.random.default_rng(0)

        device_clusters = {
            0: 0, 2: 0,
            4: 1, 5: 1, 6: 1, 7: 1, 8: 1,
            1: 2, 3: 2
        }

        for client_id in self.uploaded_ids:

            if "NBaIoT" in self.dataset and client_id in device_clusters:
                cluster_id = device_clusters[client_id]
                candidate_ids = [cid for cid in self.uploaded_ids if cid != client_id and device_clusters.get(cid) == cluster_id]

                if not candidate_ids:
                    candidate_ids = [cid for cid in self.uploaded_ids if cid != client_id]
            else:
                candidate_ids = [cid for cid in self.uploaded_ids if cid != client_id]

            if not candidate_ids:
                trust_scores[client_id] = 0.5
                trust_details[client_id] = []
                continue

            sampled_count = min(self.neighbor_count, len(candidate_ids))
            sampled_neighbors = rng.choice(candidate_ids, sampled_count, replace=False).tolist()
            client_update = update_map[client_id]
            client_norm = torch.norm(client_update).item()

            suspicious_votes = 0
            neighbor_score_list = []
            evaluation_rows = []

            for neighbor_id in sampled_neighbors:

                neighbor_client = client_lookup[neighbor_id]
                trust_score = neighbor_client.update_peer_trust_registry(
                    peer_id=client_id,
                    candidate_model=model_map[client_id],
                    reference_model=self.global_model,
                    max_batches=self.trust_eval_batches,
                )

                neighbor_update = update_map[neighbor_id]
                neighbor_norm = torch.norm(neighbor_update).item()
                norm_ratio = client_norm / max(neighbor_norm, 1e-12)
                cosine_score = F.cosine_similarity(
                    client_update.unsqueeze(0),
                    neighbor_update.unsqueeze(0),
                    dim=1
                ).item()

                heuristic_flag = norm_ratio > 3.0 or norm_ratio < (1 / 3.0) or cosine_score < 0
                if heuristic_flag:
                    suspicious_votes += 1

                neighbor_score_list.append(trust_score)
                evaluation_rows.append(
                    {
                        "neighbor_id": neighbor_id,
                        "trust_score": trust_score,
                        "cosine_score": float(cosine_score),
                        "norm_ratio": float(norm_ratio),
                    }
                )

            mean_trust_score = float(np.mean(neighbor_score_list)) if neighbor_score_list else 0.5
            trust_scores[client_id] = mean_trust_score
            trust_details[client_id] = evaluation_rows

            if suspicious_votes >= max(1, (sampled_count + 1) // 2) or mean_trust_score < self.trust_score_threshold:
                flagged_ids.add(client_id)

        self.last_neighbor_flags = sorted(flagged_ids)
        self.last_trust_scores = trust_scores
        self.last_trust_details = trust_details
        if self.last_neighbor_flags:
            print(f"Cluster-Check flagged clients: {self.last_neighbor_flags}")
        print(f"Cluster Trust registry averages: { {cid: round(score, 4) for cid, score in trust_scores.items()} }")

    def detect_unknown_anomalies(self):
        update_vectors = [self.get_update_vector(model) for model in self.uploaded_models]
        update_norms = np.array([torch.norm(update_vector).item() for update_vector in update_vectors], dtype=float)
        mean_norm = float(np.mean(update_norms))
        std_norm = float(np.std(update_norms))
        threshold = mean_norm + std_norm

        flagged_ids = []
        for client_id, norm_value in zip(self.uploaded_ids, update_norms):
            if norm_value > threshold:
                flagged_ids.append(client_id)

        self.last_unknown_anomaly_flags = flagged_ids
        if flagged_ids:
            print(
                f"Warning: unknown anomaly detected from clients {flagged_ids} "
                f"(norm threshold={threshold:.4f}, norms={np.round(update_norms, 4).tolist()})"
            )

    def log_round_detection_details(self, round_idx, threshold, client_logs):
        self.round_detection_logs.append({
            "round": round_idx,
            "ae_threshold": float(threshold),
            "clients": client_logs,
        })

        if not self.log_detection_details:
            return

        for client_log in client_logs:
            print(
                "Detection detail | "
                f"round={round_idx} | "
                f"client={client_log['client_id']} | "
                f"cosine={client_log['cosine_score']:.4f} | "
                f"norm={client_log['update_norm']:.4f} | "
                f"trust={client_log['trust_score']:.4f} | "
                f"recon_error={client_log['reconstruction_error']:.6f} | "
                f"threshold={threshold:.6f} | "
                f"reasons={client_log['reasons']}"
            )

    def apply_learning_based_defense(self):
        update_vectors = [self.get_update_vector(model) for model in self.uploaded_models]
        similarity_scores = self.compute_similarity_scores(update_vectors)
        update_norms = np.array([torch.norm(update_vector).item() for update_vector in update_vectors], dtype=float)
        trust_scores = np.array(
            [self.last_trust_scores.get(client_id, 0.5) for client_id in self.uploaded_ids],
            dtype=float,
        )

        reference_indices = self.select_reference_update_indices(similarity_scores, update_norms, trust_scores)
        reference_vectors = [update_vectors[idx] for idx in reference_indices]
        self.update_normal_reference_buffer(reference_vectors)
        train_vectors = self.normal_update_buffer if self.normal_update_buffer else reference_vectors
        self.train_update_autoencoder(train_vectors)

        reconstruction_errors = self.compute_reconstruction_errors(update_vectors)
        reference_errors = reconstruction_errors[reference_indices] if reference_indices else reconstruction_errors
        threshold = float(np.mean(reference_errors) + self.ae_threshold_std * np.std(reference_errors))
        if threshold <= 0:
            threshold = float(np.max(reference_errors) + 1e-8)

        mean_similarity = float(np.mean(similarity_scores))
        std_similarity = float(np.std(similarity_scores))
        similarity_threshold = mean_similarity - std_similarity
        mean_norm = float(np.mean(update_norms))
        std_norm = float(np.std(update_norms))
        upper_norm_threshold = mean_norm + std_norm
        lower_norm_threshold = max(0.0, mean_norm - std_norm)

        kept_entries = []
        filtered_ids = []
        round_idx = max(0, len(self.rs_test_acc) - 1)
        client_logs = []

        for idx, (client_id, weight, model) in enumerate(zip(self.uploaded_ids, self.uploaded_weights, self.uploaded_models)):
            reasons = []
            cosine_score = float(similarity_scores[idx])
            norm_value = float(update_norms[idx])
            trust_score = float(trust_scores[idx])
            reconstruction_error = float(reconstruction_errors[idx])

            direction_outlier = cosine_score < similarity_threshold
            magnitude_outlier = norm_value > upper_norm_threshold or norm_value < lower_norm_threshold
            neighbor_warning = client_id in self.last_neighbor_flags or trust_score < self.trust_score_threshold
            ae_anomaly = reconstruction_error > threshold

            if ae_anomaly:
                reasons.append("rekonstruksiyon_hatasi")
            if direction_outlier:
                reasons.append("yon_farki")
            if magnitude_outlier:
                reasons.append("buyukluk_farki")
            if neighbor_warning:
                reasons.append("komsu_uyarisi")

            is_anomaly = ae_anomaly or (neighbor_warning and (direction_outlier or magnitude_outlier))

            client_log = {
                "client_id": int(client_id),
                "cosine_score": cosine_score,
                "update_norm": norm_value,
                "trust_score": trust_score,
                "reconstruction_error": reconstruction_error,
                "reasons": reasons if reasons else ["normal"],
                "is_anomaly": bool(is_anomaly),
            }
            client_logs.append(client_log)
            self.last_detection_reasons[client_id] = client_log

            if is_anomaly:
                filtered_ids.append(client_id)
            else:
                kept_entries.append((client_id, weight, model))

        self.last_learning_defense_flags = filtered_ids
        self.log_round_detection_details(round_idx, threshold, client_logs)

        if not kept_entries:
            print("Learning defense filtered all clients, skipping defense for this round.")
            return

        if filtered_ids:
            print(
                f"Learning defense filtered clients: {filtered_ids} "
                f"(ae_threshold={threshold:.6f}, recon_errors={np.round(reconstruction_errors, 6).tolist()})"
            )
        else:
            print(
                f"Learning defense kept all clients "
                f"(ae_threshold={threshold:.6f}, recon_errors={np.round(reconstruction_errors, 6).tolist()})"
            )

        self.uploaded_ids = [entry[0] for entry in kept_entries]
        self.uploaded_weights = [entry[1] for entry in kept_entries]
        self.uploaded_models = [entry[2] for entry in kept_entries]

    def apply_cosine_similarity_defense(self):
        update_vectors = [self.get_update_vector(model) for model in self.uploaded_models]
        similarity_scores = self.compute_similarity_scores(update_vectors)
        mean_similarity = float(np.mean(similarity_scores))
        std_similarity = float(np.std(similarity_scores))
        similarity_threshold = mean_similarity - std_similarity

        kept_entries = []
        filtered_ids = []
        for client_id, weight, model, score in zip(
            self.uploaded_ids,
            self.uploaded_weights,
            self.uploaded_models,
            similarity_scores,
        ):
            if score >= similarity_threshold:
                kept_entries.append((client_id, weight, model))
            else:
                filtered_ids.append(client_id)

        if not kept_entries:
            print("Defense filtered all clients, skipping defense for this round.")
            return

        if filtered_ids:
            print(
                f"Defense filtered clients: {filtered_ids} "
                f"(threshold={similarity_threshold:.4f}, scores={np.round(similarity_scores, 4).tolist()})"
            )
        else:
            print(
                f"Defense kept all clients "
                f"(threshold={similarity_threshold:.4f}, scores={np.round(similarity_scores, 4).tolist()})"
            )

        self.uploaded_ids = [entry[0] for entry in kept_entries]
        self.uploaded_weights = [entry[1] for entry in kept_entries]
        self.uploaded_models = [entry[2] for entry in kept_entries]

    def save_global_model(self):
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        torch.save(self.global_model, model_path)

    def load_model(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        assert (os.path.exists(model_path))
        self.global_model = torch.load(model_path)

    def model_exists(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        return os.path.exists(model_path)

    def save_results(self):
        algo = self.dataset + "_" + self.algorithm
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        if (len(self.rs_test_acc)):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)

            if self.round_detection_logs:
                log_path = result_path + "{}_detection_logs.json".format(algo)
                with open(log_path, "w", encoding="utf-8") as handle:
                    json.dump(self.round_detection_logs, handle, indent=2)
                print("Detection log path: " + log_path)

    def save_item(self, item, item_name):
        if not os.path.exists(self.save_folder_name):
            os.makedirs(self.save_folder_name)
        torch.save(item, os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def load_item(self, item_name):
        return torch.load(os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def test_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            self.fine_tuning_new_clients()
            return self.test_metrics_new_clients()

        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.clients]

        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            return [0], [1], [0]

        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            num_samples.append(ns)
            losses.append(cl*1.0)

        ids = [c.id for c in self.clients]

        return ids, num_samples, losses

    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()
        stats_train = self.train_metrics()

        test_acc = sum(stats[2])*1.0 / sum(stats[1])
        test_auc = sum(stats[3])*1.0 / sum(stats[1])
        train_loss = sum(stats_train[2])*1.0 / sum(stats_train[1])
        accs = [a / n for a, n in zip(stats[2], stats[1])]
        aucs = [a / n for a, n in zip(stats[3], stats[1])]

        if acc == None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)

        if loss == None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)

        print("Averaged Train Loss: {:.4f}".format(train_loss))
        print("Averaged Test Accuracy: {:.4f}".format(test_acc))
        print("Averaged Test AUC: {:.4f}".format(test_auc))

        print("Std Test Accuracy: {:.4f}".format(np.std(accs)))
        print("Std Test AUC: {:.4f}".format(np.std(aucs)))

    def print_(self, test_acc, test_auc, train_loss):
        print("Average Test Accuracy: {:.4f}".format(test_acc))
        print("Average Test AUC: {:.4f}".format(test_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        for acc_ls in acc_lss:
            if top_cnt is not None and div_value is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_top and find_div:
                    pass
                else:
                    return False
            elif top_cnt is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if find_top:
                    pass
                else:
                    return False
            elif div_value is not None:
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_div:
                    pass
                else:
                    return False
            else:
                raise NotImplementedError
        return True

    def call_dlg(self, R):

        cnt = 0
        psnr_val = 0
        for cid, client_model in zip(self.uploaded_ids, self.uploaded_models):
            client_model.eval()
            origin_grad = []
            for gp, pp in zip(self.global_model.parameters(), client_model.parameters()):
                origin_grad.append(gp.data - pp.data)

            target_inputs = []
            trainloader = self.clients[cid].load_train_data()
            with torch.no_grad():
                for i, (x, y) in enumerate(trainloader):
                    if i >= self.batch_num_per_client:
                        break

                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)
                    output = client_model(x)
                    target_inputs.append((x, output))

            d = DLG(client_model, origin_grad, target_inputs)
            if d is not None:
                psnr_val += d
                cnt += 1

        if cnt > 0:
            print('PSNR value is {:.2f} dB'.format(psnr_val / cnt))
        else:
            print('PSNR error')

    def set_new_clients(self, clientObj):
        for i in range(self.num_clients, self.num_clients + self.num_new_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args,
                            id=i,
                            train_samples=len(train_data),
                            test_samples=len(test_data),
                            train_slow=False,
                            send_slow=False,
                            is_malicious=(i in self.malicious_client_ids),
                            attack_type=self.client_attack_map.get(i, "none"))
            self.new_clients.append(client)

    def fine_tuning_new_clients(self):
        for client in self.new_clients:
            client.set_parameters(self.global_model)
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()
            client.model.train()
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    def test_metrics_new_clients(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.new_clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]

        return ids, num_samples, tot_correct, tot_auc

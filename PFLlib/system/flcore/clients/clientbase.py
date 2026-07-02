import copy
import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn.preprocessing import label_binarize
from sklearn import metrics
from utils.data_utils import read_client_data

import numpy as np

class Client(object):
    """
    Base class for clients in federated learning.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        torch.manual_seed(0)
        self.model = copy.deepcopy(args.model)
        self.algorithm = args.algorithm
        self.dataset = args.dataset
        self.device = args.device
        self.id = id
        self.save_folder_name = args.save_folder_name

        self.num_classes = args.num_classes
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_epochs = args.local_epochs
        self.few_shot = args.few_shot
        self.is_malicious = kwargs.get('is_malicious', False)
        self.attack_type = kwargs.get('attack_type', args.attack_type)
        self.gradient_scale = args.gradient_scale
        self.label_flip_rate = args.label_flip_rate

        self.has_BatchNorm = False
        for layer in self.model.children():
            if isinstance(layer, nn.BatchNorm2d):
                self.has_BatchNorm = True
                break

        self.train_slow = kwargs['train_slow']
        self.send_slow = kwargs['send_slow']
        self.train_time_cost = {'num_rounds': 0, 'total_cost': 0.0}
        self.send_time_cost = {'num_rounds': 0, 'total_cost': 0.0}

        self.loss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer,
            gamma=args.learning_rate_decay_gamma
        )
        self.learning_rate_decay = args.learning_rate_decay

        self.peer_trust_registry = {}

    def _flip_binary_labels(self, data):
        if self.label_flip_rate <= 0:
            return data

        poisoned_data = []
        flip_count = int(len(data) * min(self.label_flip_rate, 1.0))
        rng = np.random.default_rng(self.id)
        flip_indices = set(rng.choice(len(data), size=flip_count, replace=False).tolist()) if flip_count > 0 else set()

        for idx, (x, y) in enumerate(data):
            if idx in flip_indices:
                poisoned_label = 1 - int(y.item())
                poisoned_data.append((x, torch.tensor(poisoned_label, dtype=y.dtype)))
            else:
                poisoned_data.append((x, y))
        return poisoned_data

    def load_train_data(self, batch_size=None):
        if batch_size == None:
            batch_size = self.batch_size
        train_data = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
        if self.is_malicious and self.attack_type == "label_flipping" and self.num_classes == 2:
            train_data = self._flip_binary_labels(train_data)

        if "NBaIoT" in self.dataset:

            timing_windows = {

                0: 500, 2: 500,

                4: 1000, 5: 1000, 6: 1000, 7: 1000, 8: 1000,

                1: 200, 3: 200
            }

            window_size = timing_windows.get(self.id, 500)

            if not hasattr(self, 'current_round'):
                self.current_round = 0

            start_idx = self.current_round * window_size
            end_idx = start_idx + window_size

            if start_idx >= len(train_data):
                self.current_round = 0
                start_idx = 0
                end_idx = window_size
            elif end_idx > len(train_data):
                end_idx = len(train_data)

            current_window_data = train_data[start_idx:end_idx]

            history_weight = 0.1
            history_samples_count = int(len(current_window_data) * history_weight)

            if start_idx > 0 and history_samples_count > 0:

                past_data = train_data[0:start_idx]

                import random

                sampled_history_data = random.sample(past_data, min(history_samples_count, len(past_data)))

                final_train_data = current_window_data + sampled_history_data
            else:

                final_train_data = current_window_data

            self.current_round += 1
            train_data = final_train_data

        return DataLoader(train_data, batch_size, drop_last=True, shuffle=True)

    def load_test_data(self, batch_size=None):
        if batch_size == None:
            batch_size = self.batch_size
        test_data = read_client_data(self.dataset, self.id, is_train=False, few_shot=self.few_shot)
        return DataLoader(test_data, batch_size, drop_last=False, shuffle=True)

    def set_parameters(self, model):
        for new_param, old_param in zip(model.parameters(), self.model.parameters()):
            old_param.data = new_param.data.clone()

    def clone_model(self, model, target):
        for param, target_param in zip(model.parameters(), target.parameters()):
            target_param.data = param.data.clone()

    def update_parameters(self, model, new_params):
        for param, new_param in zip(model.parameters(), new_params):
            param.data = new_param.data.clone()

    def get_upload_model(self, global_model):
        upload_model = copy.deepcopy(self.model)
        if not self.is_malicious or self.attack_type != "gradient_scaling":
            return upload_model

        with torch.no_grad():
            for upload_param, global_param in zip(upload_model.parameters(), global_model.parameters()):
                scaled_update = (upload_param.data - global_param.data) * self.gradient_scale
                upload_param.data = global_param.data + scaled_update

        return upload_model

    def evaluate_candidate_model(self, candidate_model, reference_model=None, max_batches=1):
        testloader = self.load_test_data()
        candidate_copy = copy.deepcopy(candidate_model)
        candidate_copy.eval()

        reference_copy = None
        if reference_model is not None:
            reference_copy = copy.deepcopy(reference_model)
            reference_copy.eval()

        candidate_loss = 0.0
        reference_loss = 0.0
        candidate_correct = 0
        sample_count = 0

        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(testloader):
                if batch_idx >= max_batches:
                    break

                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                candidate_output = candidate_copy(x)
                candidate_batch_loss = self.loss(candidate_output, y)
                candidate_loss += candidate_batch_loss.item() * y.shape[0]
                candidate_correct += (torch.argmax(candidate_output, dim=1) == y).sum().item()
                sample_count += y.shape[0]

                if reference_copy is not None:
                    reference_output = reference_copy(x)
                    reference_batch_loss = self.loss(reference_output, y)
                    reference_loss += reference_batch_loss.item() * y.shape[0]

        if sample_count == 0:
            return {
                "candidate_loss": 0.0,
                "reference_loss": 0.0,
                "candidate_acc": 0.0,
                "sample_count": 0,
                "loss_delta": 0.0,
            }

        candidate_loss /= sample_count
        candidate_acc = candidate_correct / sample_count
        if reference_copy is not None:
            reference_loss /= sample_count
        loss_delta = candidate_loss - reference_loss if reference_copy is not None else candidate_loss

        return {
            "candidate_loss": candidate_loss,
            "reference_loss": reference_loss,
            "candidate_acc": candidate_acc,
            "sample_count": sample_count,
            "loss_delta": loss_delta,
        }

    def update_peer_trust_registry(self, peer_id, candidate_model, reference_model, max_batches=1):
        """
        Bir istemci, baska bir istemcinin modelini kendi test verisinde olcup
        yerel guven siciline hareketli ortalama ile yazar.
        """
        evaluation = self.evaluate_candidate_model(candidate_model, reference_model, max_batches)
        trust_score = float(1.0 / (1.0 + np.exp(4.0 * evaluation["loss_delta"])))

        if peer_id not in self.peer_trust_registry:
            self.peer_trust_registry[peer_id] = {
                "score": trust_score,
                "votes": 1,
                "last_delta": evaluation["loss_delta"],
            }
        else:
            old_score = self.peer_trust_registry[peer_id]["score"]

            alpha = 0.7
            beta = 2.0

            base_new_score = (old_score * alpha) + (trust_score * (1 - alpha))

            penalty = 0.0
            if trust_score < old_score:
                penalty = beta * (old_score - trust_score)

            new_score = base_new_score * np.exp(-penalty)

            self.peer_trust_registry[peer_id]["score"] = new_score
            self.peer_trust_registry[peer_id]["votes"] += 1
            self.peer_trust_registry[peer_id]["last_delta"] = evaluation["loss_delta"]

        return trust_score

    def test_metrics(self):
        testloaderfull = self.load_test_data()

        self.model.eval()

        test_acc = 0
        test_num = 0
        y_prob = []
        y_true = []

        with torch.no_grad():
            for x, y in testloaderfull:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)

                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

                y_prob.append(output.detach().cpu().numpy())
                nc = self.num_classes
                if self.num_classes == 2:
                    nc += 1
                lb = label_binarize(y.detach().cpu().numpy(), classes=np.arange(nc))
                if self.num_classes == 2:
                    lb = lb[:, :2]
                y_true.append(lb)

        y_prob = np.concatenate(y_prob, axis=0)
        y_true = np.concatenate(y_true, axis=0)

        auc = metrics.roc_auc_score(y_true, y_prob, average='micro')

        return test_acc, test_num, auc

    def train_metrics(self):
        trainloader = self.load_train_data()

        self.model.eval()

        train_num = 0
        losses = 0
        with torch.no_grad():
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                loss = self.loss(output, y)
                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        return losses, train_num

    def save_item(self, item, item_name, item_path=None):
        if item_path == None:
            item_path = self.save_folder_name
        if not os.path.exists(item_path):
            os.makedirs(item_path)
        torch.save(item, os.path.join(item_path, "client_" + str(self.id) + "_" + item_name + ".pt"))

    def load_item(self, item_name, item_path=None):
        if item_path == None:
            item_path = self.save_folder_name
        return torch.load(os.path.join(item_path, "client_" + str(self.id) + "_" + item_name + ".pt"))

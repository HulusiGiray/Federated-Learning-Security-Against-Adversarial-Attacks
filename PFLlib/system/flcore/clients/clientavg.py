import copy
import torch
import numpy as np
import time
from flcore.clients.clientbase import Client

class clientAVG(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

    def train(self):
        trainloader = self.load_train_data()

        self.model.train()

        start_time = time.time()

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)

        args = getattr(self, "args", None)
        use_early_stop = bool(getattr(args, "local_early_stop", False))
        stop_delta = float(getattr(args, "local_early_stop_delta", 1e-4))
        stop_patience = int(getattr(args, "local_early_stop_patience", 1))
        min_epochs_before_stop = int(getattr(args, "local_early_stop_min_epochs", 1))

        best_loss = float("inf")
        stall = 0
        epochs_completed = 0

        for epoch in range(max_local_epochs):
            epoch_loss_sum = 0.0
            n_batches = 0

            for i, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))
                output = self.model(x)
                loss = self.loss(output, y)
                epoch_loss_sum += float(loss.detach().cpu().item())
                n_batches += 1
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            epochs_completed += 1
            avg_epoch_loss = epoch_loss_sum / max(n_batches, 1)

            if use_early_stop:
                improved = avg_epoch_loss < best_loss - stop_delta
                if improved:
                    best_loss = avg_epoch_loss
                    stall = 0
                else:
                    if epochs_completed >= min_epochs_before_stop:
                        stall += 1
                        if stall >= stop_patience:
                            break
            else:
                best_loss = min(best_loss, avg_epoch_loss)

        self.local_epochs_completed = epochs_completed

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

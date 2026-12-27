"""Autoencodeurs PyTorch, légers, CPU, reconstruction multivariée."""
from __future__ import annotations
import random
import numpy as np
import torch
from torch import nn


class DenseAutoencoder(nn.Module):
    def __init__(self, width: int, n_features: int, latent: int = 32):
        super().__init__()
        self.width = width
        self.n_features = n_features
        dim = width * n_features
        self.encoder = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, dim))

    def forward(self, x):
        return self.decoder(self.encoder(x.flatten(1))).reshape(-1, self.width, self.n_features)


class LSTMAutoencoder(nn.Module):
    """L'encodeur résume la séquence; le décodeur reconstruit les 30 pas."""
    def __init__(self, width: int, n_features: int, hidden: int = 32, latent: int = 16):
        super().__init__()
        self.width = width
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, batch_first=True)
        self.output = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        z = self.to_latent(hidden[-1])
        repeated = z.unsqueeze(1).expand(-1, x.shape[1], -1).contiguous()
        reconstructed, _ = self.decoder(repeated)
        return self.output(reconstructed)


class NeuralDetector:
    def __init__(self, name, width, n_features, seed, epochs, batch_size, threads):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(max(1, threads))
        self.name = name
        self.width = width
        self.n_features = n_features
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.model = DenseAutoencoder(width, n_features) if name == "dense_ae" else LSTMAutoencoder(width, n_features)
        self.model.to("cpu")

    def fit(self, x):
        self.model.train()
        optim = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = nn.MSELoss()
        rng = np.random.default_rng(self.seed)
        logs = []
        for epoch in range(self.epochs):
            order = rng.permutation(len(x))
            total = 0.0
            count = 0
            for start in range(0, len(order), self.batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(x[order[start:start + self.batch_size]], dtype=np.float32))
                optim.zero_grad(set_to_none=True)
                prediction = self.model(batch)
                loss = criterion(prediction, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Erreur numérique à l'entraînement")
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optim.step()
                count += len(batch)
                total += float(loss.item()) * len(batch)
            logs.append(total / count)
            print(f"    {self.name}: epoch {epoch+1}/{self.epochs}, loss={logs[-1]:.6f}", flush=True)
        return logs

    @torch.inference_mode()
    def score(self, x, batch_size=512):
        self.model.eval()
        all_scores, all_contributions = [], []
        for pos in range(0, len(x), batch_size):
            batch = torch.from_numpy(np.array(x[pos:pos + batch_size], dtype=np.float32, copy=True, order="C"))
            estimate = self.model(batch)
            # Erreur de reconstruction agrégée sur le temps, par dimension.
            contribution = (estimate - batch).square().mean(dim=1)
            all_scores.append(contribution.mean(dim=1).cpu().numpy())
            all_contributions.append(contribution.cpu().numpy())
        return np.concatenate(all_scores), np.concatenate(all_contributions)

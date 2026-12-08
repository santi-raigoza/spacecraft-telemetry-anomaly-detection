"""Detectors: fit(X, X_val) and score(X); higher = more anomalous."""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from torch import nn


class IForestDetector:
    name = "iforest"
    def __init__(self, seed=0, **kw):
        self.seed, self.kw = seed, kw
    def fit(self, X, X_val=None):
        self.model = IsolationForest(random_state=self.seed, **self.kw).fit(X)
        return self
    def score(self, X):
        return -self.model.score_samples(X)


class KMeansDetector:
    name = "kmeans"
    def __init__(self, k=10, seed=0):
        self.k, self.seed = k, seed
    def fit(self, X, X_val=None):
        self.model = KMeans(self.k, n_init=10, random_state=self.seed).fit(X)
        return self
    def score(self, X):
        return self.model.transform(X).min(axis=1)


class PCADetector:
    name = "pca"
    def __init__(self, n_components=10, seed=0):
        self.n_components, self.seed = n_components, seed
    def fit(self, X, X_val=None):
        # at most one component per feature
        n = min(self.n_components, X.shape[1])
        self.model = PCA(n, random_state=self.seed).fit(X)
        return self
    def score(self, X):
        recon = self.model.inverse_transform(self.model.transform(X))
        return ((X - recon) ** 2).mean(axis=1)


class AEDetector:
    """Dense autoencoder with early stopping on validation loss."""
    name = "autoencoder"
    def __init__(self, hidden=32, latent=8, epochs=300, patience=20, batch_size=64, lr=1e-3, seed=0):
        self.hidden, self.latent = hidden, latent
        self.epochs, self.patience, self.batch_size, self.lr = epochs, patience, batch_size, lr
        self.seed = seed

    def fit(self, X, X_val):
        torch.manual_seed(self.seed)
        X, X_val = np.asarray(X, dtype=np.float32), np.asarray(X_val, dtype=np.float32)
        d = X.shape[1]
        self.net = nn.Sequential(
            nn.Linear(d, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.latent), nn.ReLU(),
            nn.Linear(self.latent, self.hidden), nn.ReLU(), nn.Linear(self.hidden, d),
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xt = torch.from_numpy(X)
        best, best_state, wait, self.history = np.inf, None, 0, []
        for epoch in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(Xt)).split(self.batch_size):
                opt.zero_grad()
                loss = ((self.net(Xt[idx]) - Xt[idx]) ** 2).mean()
                loss.backward()
                opt.step()
            val_loss = self.score(X_val).mean()
            self.history.append(val_loss)
            if val_loss < best:
                best, wait = val_loss, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def score(self, X):
        self.net.eval()
        with torch.no_grad():
            Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
            return ((self.net(Xt) - Xt) ** 2).mean(dim=1).numpy()


class RunLengthDetector:
    """Rule baseline: score = `current_flat` of unstandardized `summary` features."""
    name = "runlength"
    def __init__(self, column=4):
        self.column = column
    def fit(self, X, X_val=None):
        return self
    def score(self, X):
        return np.asarray(X)[:, self.column].astype(float)

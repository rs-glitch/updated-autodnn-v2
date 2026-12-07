"""
The deep network: many small networks trained as one.

``NeuralNet`` follows the TabM design (Gorishniy et al., 2024). ``members``
networks share their hidden weights but each sees its inputs through its own
scaling and has its own output layer. They are trained together and their
predictions averaged, which gives most of the accuracy of an ensemble for little
more than the cost of one network. Numeric inputs first pass through a
piecewise-linear encoding, so the network can bend sharply at a threshold.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from . import RANDOM_SEED


def _torch():
    """Import torch on first use, so loading a saved model never needs it."""
    import torch
    torch.set_num_threads(1)        # parallelism comes from running folds side by side
    return torch


def _bin_edges(column: np.ndarray, bins: int) -> np.ndarray:
    """Quantile edges with repeats removed; a constant column gets one bin of width 1."""
    edges = np.unique(np.quantile(column, np.linspace(0, 1, bins + 1)))
    return edges if len(edges) > 1 else np.array([edges[0], edges[0] + 1.0])


class _Encoder:
    """
    Each number becomes the share of every quantile bin that it fills, alongside its standardised value.
    With no bins it is only standardised.
    """

    def fit(self, X, bins):
        self.low, self.high = X.min(axis=0), X.max(axis=0)
        self.mean, self.std = X.mean(axis=0), X.std(axis=0)
        self.std = np.where(self.std > 1e-12, self.std, 1.0)
        self.edges = [_bin_edges(X[:, j], bins) for j in range(X.shape[1])] if bins else []
        return self

    def __call__(self, X):
        # Values beyond the training range are held at its edge.
        X = np.clip(X, self.low, self.high)
        parts = [(X - self.mean) / self.std]
        for j, edges in enumerate(self.edges):
            if len(edges) > 2:          # two-valued columns need no encoding
                parts.append(np.clip((X[:, [j]] - edges[:-1]) / np.diff(edges), 0, 1))
        return np.concatenate(parts, axis=1).astype(np.float32)


class _NeuralNet(BaseEstimator):
    """
    Shared code for the regressor and classifier. `members` is the number of networks trained
    as one; `bins` = 0 turns off the piecewise-linear encoding. Training runs for `epochs`, fewer
    if that would pass about `max_steps` batches (never under 8), and stops early if the validation
    loss stalls.
    """
    _classes = False

    def __init__(self, width=128, depth=2, members=8, dropout=0.0, learning_rate=0.002,
                 weight_decay=0.0003, bins=24, epochs=80, max_steps=2000, seed=RANDOM_SEED):
        self.width, self.depth, self.members = width, depth, members
        self.dropout, self.learning_rate, self.weight_decay = dropout, learning_rate, weight_decay
        self.bins, self.epochs, self.max_steps, self.seed = bins, epochs, max_steps, seed

    def _build(self, torch, inputs, outputs):
        nn, k, width = torch.nn, self.members, int(self.width)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                # Random signs per member, as in TabM, so the members differ from the first step.
                self.scale = nn.Parameter(torch.randn(k, inputs).sign())
                sizes = [inputs] + [width] * int(model.depth)
                self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
                self.mix = nn.ParameterList(nn.Parameter(torch.ones(k, b)) for b in sizes[1:])
                self.drop = nn.Dropout(model.dropout)
                bound = 1 / np.sqrt(width)             # the range nn.Linear uses for its own weights
                self.head = nn.Parameter(torch.empty(k, width, outputs).uniform_(-bound, bound))
                self.bias = nn.Parameter(torch.zeros(k, outputs))

            def forward(self, x):                       # rows x inputs
                x = x.unsqueeze(1) * self.scale         # rows x members x inputs
                for layer, mix in zip(self.hidden, self.mix):
                    x = self.drop(torch.relu(layer(x) * mix))
                return torch.einsum("bkd,kdo->bko", x, self.head) + self.bias

        model = self                    # Network.__init__ reads depth and dropout through this name
        return Network()

    def _fit(self, X, y, outputs, stratify=None):
        from sklearn.model_selection import train_test_split
        torch = _torch()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        # At least about 20 rows per bin, so the edges are not set by a handful of values.
        self.encoder_ = _Encoder().fit(X, min(self.bins, max(2, len(X) // 20)) if self.bins else 0)
        inputs = torch.from_numpy(self.encoder_(X))
        target = torch.from_numpy(y)
        # Early stopping watches rows taken from this fold's training rows, never its validation rows.
        train, val = train_test_split(np.arange(len(X)), test_size=0.12, random_state=self.seed,
                                      stratify=stratify)
        net = self._build(torch, inputs.shape[1], outputs)
        optimiser = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay)
        cross_entropy = torch.nn.functional.cross_entropy

        def loss_of(out, true):
            """Every member is trained on its own error, not on the average."""
            if self._classes:
                return cross_entropy(out.flatten(0, 1), true.repeat_interleave(out.shape[1]))
            return ((out.squeeze(-1) - true.unsqueeze(1)) ** 2).mean()

        def validate():
            """Loss of the members' average, the prediction that is actually used."""
            net.eval()
            with torch.no_grad():
                out = net(inputs[val])
                if self._classes:
                    p = torch.softmax(out, -1).mean(1).clamp_min(1e-9)
                    return float(-torch.log(p[torch.arange(len(p)), target[val]]).mean())
                return float(((out.squeeze(-1).mean(1) - target[val]) ** 2).mean())

        batch = int(np.clip(len(train) // 24, 32, 512))       # about 24 batches an epoch, within limits
        per_epoch = int(np.ceil(len(train) / batch))
        # One warm-up and cool-down of the learning rate over a fixed budget, so
        # the time a fit takes is known in advance.
        epochs = max(8, min(int(self.epochs), int(self.max_steps) // per_epoch))
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, max_lr=self.learning_rate * 2, total_steps=epochs * per_epoch, pct_start=0.15)
        best, best_state, waited, self.history_ = np.inf, None, 0, []
        for epoch in range(epochs):
            net.train()
            order = rng.permutation(train)
            for i in range(0, len(order), batch):
                rows = order[i:i + batch]
                optimiser.zero_grad(set_to_none=True)
                loss_of(net(inputs[rows]), target[rows]).backward()
                optimiser.step()
                schedule.step()
            score = validate()
            self.history_.append(score)
            if score < best:
                best, waited = score, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
                if waited > max(12, epochs // 3):       # clearly overfitting
                    break
        if best_state:
            net.load_state_dict(best_state)
        # Plain arrays: predictions need no torch, and the model pickles cleanly.
        self.weights_ = {k: v.numpy().copy() for k, v in net.state_dict().items()}
        return self

    def _forward(self, X):
        """
    The network's forward pass redone in numpy (dropout is off at prediction time), averaging
    the members' outputs. Classes are averaged as probabilities, as in `validate`.
    """
        w, out = self.weights_, []
        encoded = self.encoder_(np.asarray(X, dtype=float))
        for start in range(0, len(encoded), 2048):     # in chunks, to bound memory on large files
            x = encoded[start:start + 2048, None, :] * w["scale"]
            for i in range(int(self.depth)):
                shape = x.shape
                x = x.reshape(-1, shape[-1]) @ w[f"hidden.{i}.weight"].T + w[f"hidden.{i}.bias"]
                x = np.maximum(x.reshape(shape[0], shape[1], -1) * w[f"mix.{i}"], 0)
            x = np.matmul(x.transpose(1, 0, 2), w["head"]).transpose(1, 0, 2) + w["bias"]
            if self._classes:
                x = np.exp(x - x.max(axis=-1, keepdims=True))      # softmax, shifted to avoid overflow
                x /= x.sum(axis=-1, keepdims=True)
            out.append(x.mean(axis=1))
        return np.concatenate(out)


class NetRegressor(RegressorMixin, _NeuralNet):
    """The network for numbers. It learns a standardised target, so the learning rate suits any units."""

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.centre_, self.spread_ = y.mean(), y.std() or 1.0
        return self._fit(X, ((y - self.centre_) / self.spread_).astype(np.float32), 1)

    def predict(self, X):
        return self._forward(X)[:, 0].astype(float) * self.spread_ + self.centre_


class NetClassifier(ClassifierMixin, _NeuralNet):
    """The network for categories."""
    _classes = True

    def fit(self, X, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        # The validation split is stratified by class unless some class has a single row,
        # which train_test_split cannot stratify.
        rare = np.bincount(codes).min() < 2
        return self._fit(X, codes.astype(np.int64), len(self.classes_), None if rare else codes)

    def predict_proba(self, X):
        return self._forward(X).astype(float)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

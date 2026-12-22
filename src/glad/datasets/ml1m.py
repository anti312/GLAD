from pathlib import Path

import numpy as np
from scipy import sparse


class Interactions:
    """Training-only MMRec adapter. All ratings are implicit positives."""

    def __init__(self, path: Path):
        users = np.loadtxt(path / "users.csv", int, delimiter=",", skiprows=1)
        items = np.loadtxt(path / "items.csv", int, delimiter=",", skiprows=1)
        for mapping in (users, items):
            if not np.array_equal(mapping[:, 0], np.arange(len(mapping))):
                raise ValueError("ID mapping must be contiguous and ordered")
            if len(np.unique(mapping[:, 1])) != len(mapping):
                raise ValueError("Duplicate original IDs")
        self.shape = len(users), len(items)
        self.dataset = self
        self.last_time = 0

    def read(self, path, seen=None):
        data = np.loadtxt(path, dtype=np.int64, skiprows=1, ndmin=2)
        users, items, _, timestamps = data.T  # traspose
        if timestamps.min() <= self.last_time:
            raise ValueError(f"Overlapping time periods at {path}")
        self.last_time = timestamps.max()
        # cration of the user-item matrix
        matrix = sparse.csr_matrix((np.ones(len(users), np.float32), (users, items)),
                                   shape=self.shape)
        if matrix.nnz != len(users) or (seen is not None and matrix.multiply(seen).nnz):
            raise ValueError(f"Repeated user/item pairs at {path}")
        if seen is None:
            counts = np.diff(matrix.indptr)
            if counts.min() == 0 or counts.max() == self.shape[1] or not matrix.sum(axis=0).all():
                raise ValueError("Train must cover all IDs and leave negatives for each user")
            self.train = matrix  # set train matrix
            self.pairs = data[:, :2].copy()
        return matrix

    def get_user_num(self):
        return self.shape[0]

    def get_item_num(self):
        return self.shape[1]

    def inter_matrix(self, form):
        return self.train.asformat(form)


def sample_negatives(train, users, rng):
    """Uniform rejection sampling using only the training CSR matrix."""
    negatives = rng.integers(train.shape[1], size=len(users))
    pending = np.arange(len(users))
    while pending.size:
        observed = np.asarray(train[users[pending], negatives[pending]]).ravel()
        pending = pending[observed != 0]
        negatives[pending] = rng.integers(train.shape[1], size=len(pending))
    return negatives

"""Simulation arrays with one plane wave per row and paired spatial augmentation."""

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

DOMAINS = ("feigin", "quasos")


class SimulationDataset(Dataset):
    """Read complex IQ and optional physical targets without loading whole arrays."""

    def __init__(self, data, domain, split, norm, *, supervised=True):
        if domain not in DOMAINS or split not in ("train", "val"):
            raise ValueError("Expected a simulation domain and train or val split")
        self.folder = Path(data) / domain / split
        self.supervised = supervised
        self.rms = np.float32(norm["input_rms_by_dataset"][domain])
        self.mean = np.asarray(norm["target_mean"], np.float32)[:, None, None]
        self.std = np.asarray(norm["target_std"], np.float32)[:, None, None]
        iq = self._open("iq.npy")
        if iq.ndim != 3 or iq.shape[1:] != (2048, 64) or not np.iscomplexobj(iq) or not len(iq):
            raise ValueError(f"{self.folder} needs complex IQ [N,2048,64]")
        self.n = len(iq)
        if supervised:
            target = self._open("target.npy")
            if target.shape != (self.n, 2, 128, 256) or not np.issubdtype(target.dtype, np.floating):
                raise ValueError(f"{self.folder} needs float targets [N,2,128,256]")
        self.iq = self.target = None

    def _open(self, name):
        return np.load(self.folder / name, mmap_mode="r", allow_pickle=False)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if self.iq is None:
            self.iq = self._open("iq.npy")
            if self.supervised:
                self.target = self._open("target.npy")
        iq = np.asarray(self.iq[index], dtype=np.complex64) / self.rms
        row = {"iq": iq}
        if self.supervised:
            target = np.asarray(self.target[index], dtype=np.float32)
            row["target"] = (target - self.mean) / self.std
        return row


class TrainingEpoch(Dataset):
    """Draw a shuffled mixture proportional to the square root of view counts."""

    def __init__(self, datasets, seed, epoch):
        self.datasets = datasets
        self.seed, self.epoch = seed, epoch
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        largest = max(map(len, datasets.values()))
        rows = []
        for domain in DOMAINS:
            count = len(datasets[domain])
            draws = round(np.sqrt(largest * count))
            indices = np.concatenate([rng.permutation(count) for _ in range((draws + count - 1) // count)])
            rows.extend((domain, i) for i in indices[:draws])
        self.rows = [rows[i] for i in rng.permutation(len(rows))]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, draw):
        domain, index = self.rows[draw]
        row = self.datasets[domain][index]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, draw]))
        if rng.random() < 0.5:
            row["iq"] = row["iq"][:, ::-1]
            if "target" in row:
                row["target"] = row["target"][:, ::-1, :].copy()
        phase = np.complex64(np.exp(1j * rng.uniform(-np.pi, np.pi)))
        iq = row.pop("iq") * phase
        row["input"] = np.stack((iq.real, iq.imag), axis=0)
        return row

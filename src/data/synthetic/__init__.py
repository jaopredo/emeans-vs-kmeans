import torch
from src.config import Config
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from ..abstract import DataloaderBuilder


class DataloaderSyntheticBuilder(DataloaderBuilder):
    def __init__(self):
        self.shuffle: bool = False
        self.batch_size: int = 32
        self.n_samples: int = 1500
        self.noise: float = 0.08

    def set_from_config(self, config: Config):
        if config.data.name != "synthetic":
            raise ValueError("Config data type is not 'synthetic'.")
        
        self.shuffle = config.data.shuffle
        self.batch_size = config.data.batch_size
        self.n_samples = config.data.n_samples
        self.noise = config.data.noise

        return self

    def set_shuffle(self, shuffle: bool):
        self.shuffle = shuffle
        return self

    def set_batch_size(self, batch_size: int):
        self.batch_size = batch_size
        return self

    def set_n_samples(self, n_samples: int):
        self.n_samples = n_samples
        return self

    def set_noise(self, noise: float):
        self.noise = noise
        return self

    def build(self):
        X, y = make_moons(n_samples=1500, noise=0.08, random_state=0)
        X = StandardScaler().fit_transform(X)

        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        loader = DataLoader(dataset, batch_size=256, shuffle=False)

        return loader

import torch
from src.config import Config
from typing import cast
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from ..abstract import DataloaderBuilder


class DataloaderDigitsBuilder(DataloaderBuilder):
    def __init__(self):
        self.shuffle: bool = False
        self.batch_size: int = 32

    def set_from_config(self, config: Config):
        if config.data.name != "digits":
            raise ValueError("Config data type is not 'digits'.")
        
        self.shuffle = config.data.shuffle
        self.batch_size = config.data.batch_size

        return self

    def set_shuffle(self, shuffle: bool):
        self.shuffle = shuffle
        return self

    def set_batch_size(self, batch_size: int):
        self.batch_size = batch_size
        return self

    def build(self):
        X, y = load_digits(return_X_y=True)
        
        X = StandardScaler().fit_transform(X)

        dataset = cast(
            Dataset[tuple[torch.Tensor, int]],
            TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        )

        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle)

        return loader

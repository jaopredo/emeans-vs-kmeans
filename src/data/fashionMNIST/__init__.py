from typing import Optional
from src.config import Config
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from sklearn.decomposition import PCA
from ..abstract import DataloaderBuilder


class DataloaderFashionMNISTBuilder(DataloaderBuilder):
    def __init__(self):
        self.root: Optional[str] = None
        self.download: bool = True
        self.shuffle: bool = False
        self.batch_size: int = 32
        self.n_subsample: int = 5000
        self.pca_components: int = 50

    def set_from_config(self, config: Config):
        if config.data.name != "fashion_mnist":
            raise ValueError("Config data type is not 'fashion_mnist'.")
        
        self.root = config.data.root
        self.download = config.data.download
        self.shuffle = config.data.shuffle
        self.batch_size = config.data.batch_size
        self.n_subsample = config.data.n_subsample
        self.pca_components: int = config.data.pca_components

        return self

    def set_root(self, root: str):
        self.root = root
        return self

    def set_download(self, download: bool):
        self.download = download
        return self

    def set_shuffle(self, shuffle: bool):
        self.shuffle = shuffle
        return self

    def set_batch_size(self, batch_size: int):
        self.batch_size = batch_size
        return self

    def set_n_subsample(self, n_subsample: int):
        self.n_subsample = n_subsample
        return self

    def set_pca_components(self, pca_components: int):
        self.pca_components = pca_components
        return self

    def build(self):
        if self.root is None:
            raise ValueError("Root directory for FashionMNIST dataset is not set.")
        
        raw = datasets.FashionMNIST(root=self.root, train=True, download=self.download)
        X = raw.data.reshape(len(raw.data), -1).float().numpy() / 255.0
        y = raw.targets.numpy()

        # subamostra de 5000 pontos
        idx = np.random.default_rng(0).choice(len(X), size=5000, replace=False)
        X, y = X[idx], y[idx]

        X = PCA(n_components=50, random_state=0).fit_transform(X)

        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        loader = DataLoader(dataset, batch_size=256, shuffle=False)

        return loader

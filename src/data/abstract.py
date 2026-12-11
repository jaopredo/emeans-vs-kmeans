from abc import ABC, abstractmethod
from .registry import DataloaderRegistry

class DataloaderBuilder(ABC, metaclass=DataloaderRegistry):
    """Abstract class for all dataloaders in the application.
    """
    @abstractmethod
    def build(self):
        """Method to build the dataloader.
        """
        pass
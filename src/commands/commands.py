from typing import Any
from abc import ABC, abstractmethod
from .registry import CommandRegistry
from loguru import logger


class Command(ABC, metaclass=CommandRegistry):
    """Abstract base class for all commands in the application.
    """
    
    @abstractmethod
    def execute(self, *args: Any, **kwargs: Any):
        """Execute the command with the given arguments.
        """
        pass

    @classmethod
    @abstractmethod
    def get_arguments(cls) -> dict[str, Any]:
        """Returns the argumnts dict structure passed to the argparser
        """
        pass


class EvaluateCommand(Command):
    """Concrete command class for evaluating the model.
    """
    _arguments: dict[str, dict[str, Any]] = {
    }

    def execute(self, *args: Any, **kwargs: Any):
        logger.info("Executing EvaluateCommand with arguments: {} and keyword arguments: {}", args, kwargs)

    @classmethod
    def get_arguments(cls) -> dict[str, Any]:
        return cls._arguments

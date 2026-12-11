from typing import Annotated, Literal, Optional, Union

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

# extra="forbid": campo do yaml que não existe na variante escolhida vira erro
STRICT = ConfigDict(extra="forbid")


@dataclass(config=STRICT)
class Experiment:
    name: str
    seed: int
    output_dir: str


# ----------------------------- data -----------------------------
@dataclass(config=STRICT)
class SyntheticData:
    name: Literal["synthetic"]
    shuffle: bool
    batch_size: int
    n_samples: int = 1500
    noise: float = 0.08


@dataclass(config=STRICT)
class DigitsData:
    name: Literal["digits"]
    shuffle: bool
    batch_size: int


@dataclass(config=STRICT)
class FashionMnistData:
    name: Literal["fashion_mnist"]
    root: str
    download: Optional[bool]
    shuffle: bool
    batch_size: int
    n_subsample: int = 5000
    pca_components: int = 50


DataConfig = Annotated[
    Union[SyntheticData, DigitsData, FashionMnistData],
    Field(discriminator="name"),
]


# ----------------------------- model -----------------------------
@dataclass(config=STRICT)
class Model:
    pass


# ----------------------------- config -----------------------------
@dataclass(config=STRICT)
class Config:
    experiment: Experiment
    data: DataConfig
    model: Model
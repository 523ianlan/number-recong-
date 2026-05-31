from __future__ import annotations

from dataclasses import dataclass

from .config import AppConfig
from .models import HOSVDClassifier, MLP, MeanClassifier, SVDClassifier, SmallCNN


@dataclass
class ModelSuite:
    mean: MeanClassifier
    svd: SVDClassifier
    hosvd: HOSVDClassifier
    mlp: MLP
    cnn: SmallCNN


class ModelLoader:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def load_models(self) -> ModelSuite:
        classical = self.config.classical
        return ModelSuite(
            mean=MeanClassifier(),
            svd=SVDClassifier(rank=classical.svd_rank),
            hosvd=HOSVDClassifier(
                row_rank=classical.hosvd_row_rank,
                col_rank=classical.hosvd_col_rank,
                sample_rank=classical.hosvd_sample_rank,
                basis_count=classical.hosvd_basis_count,
            ),
            mlp=MLP(),
            cnn=SmallCNN(),
        )

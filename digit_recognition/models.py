from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .config import IMAGE_SIZE, NUM_CLASSES


def softmax_np(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def probabilities_from_costs(costs: np.ndarray) -> np.ndarray:
    costs = np.asarray(costs, dtype=np.float32)
    scale = max(float(np.std(costs)), 1e-6)
    scores = -(costs - float(np.min(costs))) / scale
    return softmax_np(scores)


def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    return np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1))


def mode_n_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    result = np.tensordot(matrix, tensor, axes=(1, mode))
    return np.moveaxis(result, 0, mode)


class MeanClassifier:
    def __init__(self) -> None:
        self.class_means: dict[int, np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for c in range(NUM_CLASSES):
            Xc = X[y == c]
            if len(Xc) == 0:
                raise ValueError(f"No training samples found for class {c}.")
            self.class_means[c] = Xc.mean(axis=0)

    def class_costs(self, x: np.ndarray) -> np.ndarray:
        return np.array([np.linalg.norm(x - self.class_means[c]) for c in range(NUM_CLASSES)], dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([int(np.argmin(self.class_costs(x))) for x in X], dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.stack([probabilities_from_costs(self.class_costs(x)) for x in X], axis=0)


class SVDClassifier:
    def __init__(self, rank: int = 20) -> None:
        self.rank = rank
        self.class_means: dict[int, np.ndarray] = {}
        self.class_bases: dict[int, np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for c in range(NUM_CLASSES):
            Xc = X[y == c]
            if len(Xc) == 0:
                raise ValueError(f"No training samples found for class {c}.")
            mean_c = Xc.mean(axis=0)
            Xc_centered = Xc - mean_c
            _, _, vt = np.linalg.svd(Xc_centered, full_matrices=False)
            effective_rank = min(self.rank, vt.shape[0])
            self.class_means[c] = mean_c
            self.class_bases[c] = vt[:effective_rank].T

    def class_costs(self, x: np.ndarray) -> np.ndarray:
        errors = []
        for c in range(NUM_CLASSES):
            basis = self.class_bases[c]
            z = x - self.class_means[c]
            z_hat = basis @ (basis.T @ z)
            errors.append(np.linalg.norm(z - z_hat) ** 2)
        return np.array(errors, dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([int(np.argmin(self.class_costs(x))) for x in X], dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.stack([probabilities_from_costs(self.class_costs(x)) for x in X], axis=0)


@dataclass
class HOSVDClassState:
    mean_image: np.ndarray
    U1: np.ndarray
    U2: np.ndarray
    U3: np.ndarray
    core: np.ndarray
    basis_images: np.ndarray
    basis_matrix: np.ndarray
    basis_pinv: np.ndarray


class HOSVDClassifier:
    """Formal class-specific HOSVD classifier.

    For each digit class, training images are arranged as a 3rd-order tensor:
    (rows, cols, samples). HOSVD produces U1, U2, U3 and a core tensor S.
    During prediction, the first K basis images

        A_j = U1 @ S[:, :, j] @ U2.T

    are used to reconstruct the input image via least squares:

        z_hat = sum_j alpha_j A_j

    and the class is chosen by the minimum reconstruction error.
    """

    def __init__(self, row_rank: int = 16, col_rank: int = 16, sample_rank: int = 16, basis_count: int = 12) -> None:
        self.row_rank = row_rank
        self.col_rank = col_rank
        self.sample_rank = sample_rank
        self.basis_count = basis_count
        self.class_states: dict[int, HOSVDClassState] = {}

    def fit(self, X_img: np.ndarray, y: np.ndarray) -> None:
        for c in range(NUM_CLASSES):
            Xc = X_img[y == c]
            if len(Xc) == 0:
                raise ValueError(f"No training samples found for class {c}.")

            mean_image = Xc.mean(axis=0)
            centered = Xc - mean_image
            tensor = np.moveaxis(centered, 0, -1)  # (H, W, N)

            U1_full, _, _ = np.linalg.svd(unfold(tensor, mode=0), full_matrices=False)
            U2_full, _, _ = np.linalg.svd(unfold(tensor, mode=1), full_matrices=False)
            U3_full, _, _ = np.linalg.svd(unfold(tensor, mode=2), full_matrices=False)

            r1 = min(self.row_rank, U1_full.shape[1])
            r2 = min(self.col_rank, U2_full.shape[1])
            r3 = min(self.sample_rank, U3_full.shape[1])

            U1 = U1_full[:, :r1]
            U2 = U2_full[:, :r2]
            U3 = U3_full[:, :r3]

            core = mode_n_product(tensor, U1.T, mode=0)
            core = mode_n_product(core, U2.T, mode=1)
            core = mode_n_product(core, U3.T, mode=2)

            basis_count = min(self.basis_count, core.shape[2])
            basis_images = np.stack([U1 @ core[:, :, j] @ U2.T for j in range(basis_count)], axis=0)
            basis_matrix = basis_images.reshape(basis_count, -1).T
            basis_pinv = np.linalg.pinv(basis_matrix)

            self.class_states[c] = HOSVDClassState(
                mean_image=mean_image,
                U1=U1,
                U2=U2,
                U3=U3,
                core=core,
                basis_images=basis_images,
                basis_matrix=basis_matrix,
                basis_pinv=basis_pinv,
            )

    def class_costs(self, x_img: np.ndarray) -> np.ndarray:
        errors = []
        for c in range(NUM_CLASSES):
            state = self.class_states[c]
            z_vec = (x_img - state.mean_image).reshape(-1)
            coeffs = state.basis_pinv @ z_vec
            z_hat = state.basis_matrix @ coeffs
            errors.append(np.linalg.norm(z_vec - z_hat) ** 2)
        return np.array(errors, dtype=np.float32)

    def predict(self, X_img: np.ndarray) -> np.ndarray:
        return np.array([int(np.argmin(self.class_costs(image))) for image in X_img], dtype=np.int64)

    def predict_proba(self, X_img: np.ndarray) -> np.ndarray:
        return np.stack([probabilities_from_costs(self.class_costs(image)) for image in X_img], axis=0)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IMAGE_SIZE * IMAGE_SIZE, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

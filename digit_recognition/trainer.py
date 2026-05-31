from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .config import AppConfig
from .data_processing import DatasetBundle


@dataclass
class TrainingResult:
    model: nn.Module
    history: list[tuple[int, float, float]]


def select_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")

    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        try:
            device = torch.device("cuda")
            x = torch.randn(2, 2, device=device)
            _ = x @ x
            torch.cuda.synchronize()
            return device
        except RuntimeError as exc:
            raise RuntimeError(
                "CUDA was requested, but the current PyTorch build cannot execute on this GPU. "
                f"Original error: {exc}"
            ) from exc

    if torch.cuda.is_available():
        try:
            device = torch.device("cuda")
            x = torch.randn(2, 2, device=device)
            _ = x @ x
            torch.cuda.synchronize()
            return device
        except RuntimeError as exc:
            print("CUDA is available but unusable with the current PyTorch build. Falling back to CPU.")
            print(f"CUDA fallback reason: {exc}")

    return torch.device("cpu")


class NeuralTrainer:
    def __init__(self, config: AppConfig, device: torch.device) -> None:
        self.config = config
        self.device = device

    def create_vector_loaders(self, dataset: DatasetBundle) -> tuple[DataLoader, DataLoader]:
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(dataset.train_vectors, dtype=torch.float32),
                torch.tensor(dataset.train_labels, dtype=torch.long),
            ),
            batch_size=self.config.neural.batch_size,
            shuffle=True,
        )
        test_loader = DataLoader(
            TensorDataset(
                torch.tensor(dataset.test_vectors, dtype=torch.float32),
                torch.tensor(dataset.test_labels, dtype=torch.long),
            ),
            batch_size=256,
            shuffle=False,
        )
        return train_loader, test_loader

    def create_image_loaders(self, dataset: DatasetBundle) -> tuple[DataLoader, DataLoader]:
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(dataset.train_images[:, None, :, :], dtype=torch.float32),
                torch.tensor(dataset.train_labels, dtype=torch.long),
            ),
            batch_size=self.config.neural.batch_size,
            shuffle=True,
        )
        test_loader = DataLoader(
            TensorDataset(
                torch.tensor(dataset.test_images[:, None, :, :], dtype=torch.float32),
                torch.tensor(dataset.test_labels, dtype=torch.long),
            ),
            batch_size=256,
            shuffle=False,
        )
        return train_loader, test_loader

    def evaluate_accuracy(self, model: nn.Module, loader: DataLoader) -> float:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        return correct / total

    def train(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader, name: str) -> TrainingResult:
        model = model.to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config.neural.learning_rate)
        history: list[tuple[int, float, float]] = []

        for epoch in range(self.config.neural.epochs):
            model.train()
            running_loss = 0.0
            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * y.size(0)

            train_loss = running_loss / len(train_loader.dataset)
            test_acc = self.evaluate_accuracy(model, test_loader)
            history.append((epoch + 1, train_loss, test_acc))
            print(f"{name} Epoch [{epoch + 1}/{self.config.neural.epochs}] Loss={train_loss:.4f} Test Acc={test_acc:.4f}")

        return TrainingResult(model=model, history=history)

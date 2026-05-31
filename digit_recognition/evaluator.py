from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .config import AppConfig, IMAGE_SIZE, NUM_CLASSES
from .models import HOSVDClassifier, MeanClassifier, SVDClassifier


@dataclass
class ClassificationMetrics:
    accuracy: float
    y_pred: np.ndarray
    report: str
    confusion: np.ndarray


@dataclass
class SummaryRow:
    method: str
    usps_test_accuracy: float
    my_digits_accuracy: float | str


def save_text(text: str, save_path: Path) -> None:
    save_path.write_text(text, encoding="utf-8")


class ExperimentEvaluator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.output_dir = config.output_path
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_predictions(self, y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
        return ClassificationMetrics(
            accuracy=accuracy_score(y_true, y_pred),
            y_pred=y_pred,
            report=classification_report(y_true, y_pred, digits=4),
            confusion=confusion_matrix(y_true, y_pred),
        )

    def evaluate_neural_model(self, model: nn.Module, loader: DataLoader, device: torch.device) -> ClassificationMetrics:
        model.eval()
        all_preds: list[int] = []
        all_labels: list[int] = []
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(y.cpu().numpy().tolist())

        return ClassificationMetrics(
            accuracy=correct / total,
            y_pred=np.array(all_preds, dtype=np.int64),
            report=classification_report(np.array(all_labels), np.array(all_preds), digits=4),
            confusion=confusion_matrix(np.array(all_labels), np.array(all_preds)),
        )

    def plot_image_grid(self, images: np.ndarray, labels: np.ndarray, title: str, filename: str, limit: int = 20) -> None:
        num_images = min(limit, len(images))
        if num_images == 0:
            return
        rows = 2
        cols = int(np.ceil(num_images / rows))
        plt.figure(figsize=(cols * 1.2, rows * 1.8))
        for idx in range(num_images):
            plt.subplot(rows, cols, idx + 1)
            plt.imshow(images[idx], cmap="gray")
            plt.title(str(labels[idx]))
            plt.axis("off")
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_mean_images(self, class_means: dict[int, np.ndarray], filename: str) -> None:
        plt.figure(figsize=(10, 4))
        for c in range(NUM_CLASSES):
            plt.subplot(2, 5, c + 1)
            plt.imshow(class_means[c].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray")
            plt.title(f"Mean {c}")
            plt.axis("off")
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_confusion_matrix(self, cm: np.ndarray, title: str, filename: str) -> None:
        plt.figure(figsize=(6, 5))
        plt.imshow(cm, cmap="Blues")
        plt.title(title)
        plt.colorbar()
        ticks = np.arange(NUM_CLASSES)
        plt.xticks(ticks, ticks)
        plt.yticks(ticks, ticks)
        plt.xlabel("Predicted label")
        plt.ylabel("True label")

        threshold = cm.max() / 2 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > threshold else "black"
                plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_rank_curve(self, results: list[tuple[int, float]], title: str, xlabel: str, filename: str) -> None:
        if not results:
            return
        xs = [item[0] for item in results]
        ys = [item[1] for item in results]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, marker="o")
        plt.xlabel(xlabel)
        plt.ylabel("Accuracy")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.0)
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_accuracy_comparison(self, rows: list[SummaryRow], filename: str) -> None:
        if not rows or not all(isinstance(row.my_digits_accuracy, float) for row in rows):
            return
        methods = [row.method for row in rows]
        usps_scores = [row.usps_test_accuracy for row in rows]
        my_scores = [float(row.my_digits_accuracy) for row in rows]

        x = np.arange(len(methods))
        width = 0.35

        plt.figure(figsize=(8, 5))
        plt.bar(x - width / 2, usps_scores, width, label="USPS Test")
        plt.bar(x + width / 2, my_scores, width, label="My Digits")
        plt.xticks(x, methods)
        plt.ylabel("Accuracy")
        plt.title("Accuracy Comparison")
        plt.ylim(0, 1.0)
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def save_training_curve(self, history: list[tuple[int, float, float]], title: str, filename: str) -> None:
        if not history:
            return
        epochs = [item[0] for item in history]
        losses = [item[1] for item in history]
        accs = [item[2] for item in history]

        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, losses, marker="o")
        plt.title(f"{title} Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(epochs, accs, marker="o")
        plt.title(f"{title} Test Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1.0)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def save_metrics(self, metrics: ClassificationMetrics, report_filename: str, cm_title: str, cm_filename: str) -> None:
        save_text(metrics.report, self.output_dir / report_filename)
        self.plot_confusion_matrix(metrics.confusion, cm_title, cm_filename)

    def run_svd_rank_sweep(
        self,
        X_train_vec: np.ndarray,
        y_train: np.ndarray,
        X_test_vec: np.ndarray,
        y_test: np.ndarray,
        ranks: list[int],
    ) -> list[tuple[int, float]]:
        results = []
        for rank in ranks:
            clf = SVDClassifier(rank=rank)
            clf.fit(X_train_vec, y_train)
            acc = accuracy_score(y_test, clf.predict(X_test_vec))
            results.append((rank, acc))
            print(f"SVD rank={rank}, accuracy={acc:.4f}")
        return results

    def run_hosvd_basis_sweep(
        self,
        X_train_img: np.ndarray,
        y_train: np.ndarray,
        X_test_img: np.ndarray,
        y_test: np.ndarray,
        basis_counts: list[int],
    ) -> list[tuple[int, float]]:
        results = []
        for basis_count in basis_counts:
            clf = HOSVDClassifier(
                row_rank=self.config.classical.hosvd_row_rank,
                col_rank=self.config.classical.hosvd_col_rank,
                sample_rank=max(self.config.classical.hosvd_sample_rank, basis_count),
                basis_count=basis_count,
            )
            clf.fit(X_train_img, y_train)
            acc = accuracy_score(y_test, clf.predict(X_test_img))
            results.append((basis_count, acc))
            print(f"HOSVD basis_count={basis_count}, accuracy={acc:.4f}")
        return results

    def save_summary(self, rows: list[SummaryRow]) -> None:
        csv_path = self.output_dir / "results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Method", "USPS Test Accuracy", "My Digits Accuracy"])
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "Method": row.method,
                        "USPS Test Accuracy": row.usps_test_accuracy,
                        "My Digits Accuracy": row.my_digits_accuracy,
                    }
                )

        lines = [
            f"{'Method':<10} {'USPS Test Accuracy':<20} {'My Digits Accuracy':<20}",
            "-" * 52,
        ]
        for row in rows:
            if isinstance(row.my_digits_accuracy, float):
                my_value = f"{row.my_digits_accuracy:.4f}"
            else:
                my_value = str(row.my_digits_accuracy)
            lines.append(f"{row.method:<10} {row.usps_test_accuracy:<20.4f} {my_value:<20}")
        save_text("\n".join(lines), self.output_dir / "results.txt")

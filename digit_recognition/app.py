from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import AppConfig
from .data_processing import CustomDigitsBundle, USPSDataManager, set_seed
from .evaluator import ClassificationMetrics, ExperimentEvaluator, SummaryRow
from .interactive_ui import InteractiveDigitRecognizerUI
from .model_loader import ModelLoader, ModelSuite
from .trainer import NeuralTrainer, TrainingResult, select_device


@dataclass
class ExperimentState:
    dataset_manager: USPSDataManager
    evaluator: ExperimentEvaluator
    models: ModelSuite
    device: torch.device


class HandwrittenDigitRecognitionApp:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def _evaluate_custom_digits(
        self,
        custom_digits: CustomDigitsBundle | None,
        state: ExperimentState,
        mlp_result: TrainingResult,
        cnn_result: TrainingResult,
    ) -> dict[str, float | str]:
        results: dict[str, float | str] = {
            "Mean": "N/A",
            "SVD": "N/A",
            "HOSVD": "N/A",
            "MLP": "N/A",
            "CNN": "N/A",
        }
        if custom_digits is None:
            print(f"Folder not found or empty: {self.config.data.my_digits_dir}. Skipping my_digits evaluation.")
            return results

        state.evaluator.plot_image_grid(custom_digits.images, custom_digits.labels, "My Handwritten Digits", "my_digits_samples.png")

        results["Mean"] = float((state.models.mean.predict(custom_digits.vectors) == custom_digits.labels).mean())
        results["SVD"] = float((state.models.svd.predict(custom_digits.vectors) == custom_digits.labels).mean())
        results["HOSVD"] = float((state.models.hosvd.predict(custom_digits.images) == custom_digits.labels).mean())

        my_loader_mlp = DataLoader(
            TensorDataset(
                torch.tensor(custom_digits.vectors, dtype=torch.float32),
                torch.tensor(custom_digits.labels, dtype=torch.long),
            ),
            batch_size=64,
            shuffle=False,
        )
        mlp_metrics = state.evaluator.evaluate_neural_model(mlp_result.model, my_loader_mlp, state.device)
        results["MLP"] = mlp_metrics.accuracy

        my_loader_cnn = DataLoader(
            TensorDataset(
                torch.tensor(custom_digits.images[:, None, :, :], dtype=torch.float32),
                torch.tensor(custom_digits.labels, dtype=torch.long),
            ),
            batch_size=64,
            shuffle=False,
        )
        cnn_metrics = state.evaluator.evaluate_neural_model(cnn_result.model, my_loader_cnn, state.device)
        results["CNN"] = cnn_metrics.accuracy

        print("Accuracy on my handwritten digits:")
        for method, score in results.items():
            if isinstance(score, float):
                print(f"{method:>5}: {score:.4f}")
        return results

    def _build_summary_rows(
        self,
        mean_metrics: ClassificationMetrics,
        svd_metrics: ClassificationMetrics,
        hosvd_metrics: ClassificationMetrics,
        mlp_metrics: ClassificationMetrics,
        cnn_metrics: ClassificationMetrics,
        my_digits_results: dict[str, float | str],
    ) -> list[SummaryRow]:
        return [
            SummaryRow("Mean", mean_metrics.accuracy, my_digits_results["Mean"]),
            SummaryRow("SVD", svd_metrics.accuracy, my_digits_results["SVD"]),
            SummaryRow("HOSVD", hosvd_metrics.accuracy, my_digits_results["HOSVD"]),
            SummaryRow("MLP", mlp_metrics.accuracy, my_digits_results["MLP"]),
            SummaryRow("CNN", cnn_metrics.accuracy, my_digits_results["CNN"]),
        ]

    def run(self) -> None:
        set_seed(self.config.runtime.seed)

        dataset_manager = USPSDataManager(self.config)
        evaluator = ExperimentEvaluator(self.config)
        model_loader = ModelLoader(self.config)
        models = model_loader.load_models()

        dataset = dataset_manager.load_usps_dataset()
        print("Train images:", dataset.train_images.shape)
        print("Test images :", dataset.test_images.shape)
        evaluator.plot_image_grid(dataset.train_images, dataset.train_labels, "USPS Training Samples", "usps_samples.png")

        models.mean.fit(dataset.train_vectors, dataset.train_labels)
        mean_metrics = evaluator.evaluate_predictions(dataset.test_labels, models.mean.predict(dataset.test_vectors))
        evaluator.plot_mean_images(models.mean.class_means, "mean_images.png")
        evaluator.save_metrics(mean_metrics, "report_mean.txt", "Mean Confusion Matrix", "cm_mean.png")
        print(f"Mean accuracy: {mean_metrics.accuracy:.4f}")

        models.svd.fit(dataset.train_vectors, dataset.train_labels)
        svd_metrics = evaluator.evaluate_predictions(dataset.test_labels, models.svd.predict(dataset.test_vectors))
        evaluator.save_metrics(svd_metrics, "report_svd.txt", "SVD Confusion Matrix", "cm_svd.png")
        print(f"SVD accuracy: {svd_metrics.accuracy:.4f}")

        models.hosvd.fit(dataset.train_images, dataset.train_labels)
        hosvd_metrics = evaluator.evaluate_predictions(dataset.test_labels, models.hosvd.predict(dataset.test_images))
        evaluator.save_metrics(hosvd_metrics, "report_hosvd.txt", "HOSVD Confusion Matrix", "cm_hosvd.png")
        print(f"HOSVD accuracy: {hosvd_metrics.accuracy:.4f}")

        svd_sweep = evaluator.run_svd_rank_sweep(
            dataset.train_vectors,
            dataset.train_labels,
            dataset.test_vectors,
            dataset.test_labels,
            self.config.classical.svd_sweep_ranks,
        )
        evaluator.plot_rank_curve(svd_sweep, "SVD Rank vs Accuracy", "SVD Rank", "svd_rank_curve.png")

        hosvd_sweep = evaluator.run_hosvd_basis_sweep(
            dataset.train_images,
            dataset.train_labels,
            dataset.test_images,
            dataset.test_labels,
            self.config.classical.hosvd_basis_sweep,
        )
        evaluator.plot_rank_curve(hosvd_sweep, "HOSVD Basis Count vs Accuracy", "HOSVD Basis Count", "hosvd_rank_curve.png")

        device = select_device(self.config.runtime.device)
        print(f"Using device: {device}")
        trainer = NeuralTrainer(self.config, device)
        state = ExperimentState(dataset_manager=dataset_manager, evaluator=evaluator, models=models, device=device)

        vector_train_loader, vector_test_loader = trainer.create_vector_loaders(dataset)
        mlp_result = trainer.train(models.mlp, vector_train_loader, vector_test_loader, name="MLP")
        models.mlp = mlp_result.model
        mlp_metrics = evaluator.evaluate_neural_model(models.mlp, vector_test_loader, device)
        evaluator.save_metrics(mlp_metrics, "report_mlp.txt", "MLP Confusion Matrix", "cm_mlp.png")
        evaluator.save_training_curve(mlp_result.history, "MLP", "mlp_training_curve.png")
        print(f"MLP accuracy: {mlp_metrics.accuracy:.4f}")

        image_train_loader, image_test_loader = trainer.create_image_loaders(dataset)
        cnn_result = trainer.train(models.cnn, image_train_loader, image_test_loader, name="CNN")
        models.cnn = cnn_result.model
        cnn_metrics = evaluator.evaluate_neural_model(models.cnn, image_test_loader, device)
        evaluator.save_metrics(cnn_metrics, "report_cnn.txt", "CNN Confusion Matrix", "cm_cnn.png")
        evaluator.save_training_curve(cnn_result.history, "CNN", "cnn_training_curve.png")
        print(f"CNN accuracy: {cnn_metrics.accuracy:.4f}")

        my_digits_results = self._evaluate_custom_digits(dataset_manager.load_my_digits(), state, mlp_result, cnn_result)
        summary_rows = self._build_summary_rows(
            mean_metrics,
            svd_metrics,
            hosvd_metrics,
            mlp_metrics,
            cnn_metrics,
            my_digits_results,
        )
        evaluator.save_summary(summary_rows)
        evaluator.plot_accuracy_comparison(summary_rows, "accuracy_comparison.png")

        print("\nSummary")
        for row in summary_rows:
            my_digits = f"{row.my_digits_accuracy:.4f}" if isinstance(row.my_digits_accuracy, float) else str(row.my_digits_accuracy)
            print(f"{row.method:<10} {row.usps_test_accuracy:.4f}  {my_digits}")

        print(f"\nOutputs saved to: {self.config.output_path.resolve()}")

        if self.config.runtime.interactive:
            print("Launching interactive digit recognizer window...")
            InteractiveDigitRecognizerUI(self.config, models, device).launch()

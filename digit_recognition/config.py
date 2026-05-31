from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


NUM_CLASSES = 10
IMAGE_SIZE = 16


def parse_int_list(value: str) -> list[int]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of integers.")
    try:
        return [int(item) for item in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer list: {value}") from exc


@dataclass
class DataConfig:
    data_path: str = "usps.h5"
    usps_root: str = "data"
    my_digits_dir: str = "my_digits"
    invert_my_digits: bool = True
    use_torchvision_fallback: bool = True


@dataclass
class ClassicalConfig:
    svd_rank: int = 20
    svd_sweep_ranks: list[int] = field(default_factory=lambda: [2, 5, 10, 15, 20, 30, 40, 60, 80])
    hosvd_row_rank: int = 16
    hosvd_col_rank: int = 16
    hosvd_sample_rank: int = 16
    hosvd_basis_count: int = 12
    hosvd_basis_sweep: list[int] = field(default_factory=lambda: [2, 4, 6, 8, 10, 12, 14, 16])


@dataclass
class NeuralConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3


@dataclass
class RuntimeConfig:
    output_dir: str = "outputs"
    seed: int = 42
    device: str = "auto"
    interactive: bool = False


@dataclass
class UIConfig:
    canvas_size: int = 580
    brush_size: int = 26
    background_value: int = 255
    foreground_value: int = 0
    window_width: int = 1680
    window_height: int = 960
    min_window_width: int = 1500
    min_window_height: int = 900
    auto_predict_delay_ms: int = 180


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    neural: NeuralConfig = field(default_factory=NeuralConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    @property
    def output_path(self) -> Path:
        return Path(self.runtime.output_dir)


def create_argument_parser(defaults: AppConfig | None = None) -> argparse.ArgumentParser:
    defaults = defaults or AppConfig()
    parser = argparse.ArgumentParser(description="USPS handwritten digit recognition application")

    parser.add_argument("--data", default=defaults.data.data_path, help="Path to USPS HDF5 file.")
    parser.add_argument("--usps-root", default=defaults.data.usps_root, help="Torchvision USPS download/cache directory.")
    parser.add_argument("--my-digits", default=defaults.data.my_digits_dir, help="Folder containing your own digit images.")
    parser.add_argument(
        "--no-invert-my-digits",
        action="store_true",
        help="Disable inversion when preprocessing your own handwritten digit images.",
    )
    parser.add_argument(
        "--no-torchvision-fallback",
        action="store_true",
        help="Disable fallback downloading/loading from torchvision when the HDF5 file is missing.",
    )

    parser.add_argument("--output-dir", default=defaults.runtime.output_dir, help="Directory for saved outputs.")
    parser.add_argument("--seed", type=int, default=defaults.runtime.seed, help="Random seed.")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=defaults.runtime.device,
        help="Device for neural network training.",
    )
    parser.add_argument("--interactive", action="store_true", help="Launch the handwriting UI after training.")

    parser.add_argument("--svd-rank", type=int, default=defaults.classical.svd_rank, help="Rank for the SVD classifier.")
    parser.add_argument(
        "--svd-sweep-ranks",
        type=parse_int_list,
        default=list(defaults.classical.svd_sweep_ranks),
        help="Comma-separated SVD ranks to sweep, e.g. 2,5,10,20.",
    )
    parser.add_argument("--hosvd-row-rank", type=int, default=defaults.classical.hosvd_row_rank, help="Row rank for HOSVD.")
    parser.add_argument("--hosvd-col-rank", type=int, default=defaults.classical.hosvd_col_rank, help="Column rank for HOSVD.")
    parser.add_argument(
        "--hosvd-sample-rank",
        type=int,
        default=defaults.classical.hosvd_sample_rank,
        help="Sample-mode rank for HOSVD.",
    )
    parser.add_argument(
        "--hosvd-basis-count",
        type=int,
        default=defaults.classical.hosvd_basis_count,
        help="Number of HOSVD basis images used during prediction.",
    )
    parser.add_argument(
        "--hosvd-basis-sweep",
        type=parse_int_list,
        default=list(defaults.classical.hosvd_basis_sweep),
        help="Comma-separated HOSVD basis counts to sweep, e.g. 2,4,6,8,10,12.",
    )

    parser.add_argument("--epochs", type=int, default=defaults.neural.epochs, help="Training epochs for MLP/CNN.")
    parser.add_argument("--batch-size", type=int, default=defaults.neural.batch_size, help="Mini-batch size.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=defaults.neural.learning_rate,
        help="Learning rate for neural models.",
    )

    parser.add_argument("--canvas-size", type=int, default=defaults.ui.canvas_size, help="Interactive canvas size in pixels.")
    parser.add_argument("--brush-size", type=int, default=defaults.ui.brush_size, help="Interactive brush width in pixels.")
    return parser


def build_config_from_args(args: argparse.Namespace) -> AppConfig:
    return AppConfig(
        data=DataConfig(
            data_path=args.data,
            usps_root=args.usps_root,
            my_digits_dir=args.my_digits,
            invert_my_digits=not args.no_invert_my_digits,
            use_torchvision_fallback=not args.no_torchvision_fallback,
        ),
        classical=ClassicalConfig(
            svd_rank=args.svd_rank,
            svd_sweep_ranks=list(args.svd_sweep_ranks),
            hosvd_row_rank=args.hosvd_row_rank,
            hosvd_col_rank=args.hosvd_col_rank,
            hosvd_sample_rank=args.hosvd_sample_rank,
            hosvd_basis_count=args.hosvd_basis_count,
            hosvd_basis_sweep=list(args.hosvd_basis_sweep),
        ),
        neural=NeuralConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
        ),
        runtime=RuntimeConfig(
            output_dir=args.output_dir,
            seed=args.seed,
            device=args.device,
            interactive=args.interactive,
        ),
        ui=UIConfig(
            canvas_size=args.canvas_size,
            brush_size=args.brush_size,
        ),
    )


def build_config_from_cli(argv: Sequence[str] | None = None) -> AppConfig:
    parser = create_argument_parser()
    args = parser.parse_args(argv)
    return build_config_from_args(args)

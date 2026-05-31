from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision.datasets import USPS

from .config import AppConfig, IMAGE_SIZE, NUM_CLASSES


@dataclass
class DatasetBundle:
    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray

    @property
    def train_vectors(self) -> np.ndarray:
        return self.train_images.reshape(len(self.train_images), -1)

    @property
    def test_vectors(self) -> np.ndarray:
        return self.test_images.reshape(len(self.test_images), -1)


@dataclass
class CustomDigitsBundle:
    images: np.ndarray
    labels: np.ndarray

    @property
    def vectors(self) -> np.ndarray:
        return self.images.reshape(len(self.images), -1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_2d_images(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        return array
    if array.ndim == 2 and array.shape[1] == IMAGE_SIZE * IMAGE_SIZE:
        return array.reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    raise ValueError(f"Unsupported image shape: {array.shape}")


def normalize_images(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    if array.min() < 0:
        array = array - array.min()
    if array.max() > 1:
        array = array / 255.0 if array.max() <= 255 else array / array.max()
    return array


def preprocess_digit_array(array: np.ndarray, invert: bool = True) -> np.ndarray:
    array = array.astype(np.float32)

    if invert:
        array = 255.0 - array

    if array.max() > 0:
        array /= array.max()

    coords = np.argwhere(array > 0.1)
    if len(coords) > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        array = array[y0:y1, x0:x1]

    h, w = array.shape
    scale = 12.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    pil_image = Image.fromarray((array * 255).astype(np.uint8))
    resized = pil_image.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    resized_array = np.array(resized, dtype=np.float32) / 255.0

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    y_start = (IMAGE_SIZE - new_h) // 2
    x_start = (IMAGE_SIZE - new_w) // 2
    canvas[y_start : y_start + new_h, x_start : x_start + new_w] = resized_array
    return canvas


def preprocess_pil_digit(image: Image.Image, invert: bool = True) -> np.ndarray:
    return preprocess_digit_array(np.array(image.convert("L"), dtype=np.float32), invert=invert)


class USPSDataManager:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def resolve_data_path(self, data_path: str) -> Path:
        requested_path = Path(data_path).expanduser()
        if requested_path.exists():
            return requested_path.resolve()

        search_roots = []
        for root in [Path.cwd(), Path.home() / "Downloads", Path.home() / "Desktop", Path.home() / "Documents"]:
            if root.exists() and root not in search_roots:
                search_roots.append(root)

        requested_name = requested_path.name.lower()
        requested_stem = requested_path.stem.lower()
        preferred_patterns = []

        if requested_name:
            preferred_patterns.extend([requested_name, f"*{requested_stem}*.h5", f"*{requested_stem}*.hdf5"])

        preferred_patterns.extend(["*usps*.h5", "*usps*.hdf5"])
        fallback_patterns = ["*.h5", "*.hdf5"]

        matches: list[Path] = []
        seen = set()
        for patterns in [preferred_patterns, fallback_patterns]:
            for root in search_roots:
                for pattern in patterns:
                    for path in root.rglob(pattern):
                        if not path.is_file():
                            continue
                        resolved = path.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            matches.append(resolved)
            if matches:
                break

        if len(matches) == 1:
            print(f"Auto-detected USPS dataset: {matches[0]}")
            return matches[0]

        searched = ", ".join(str(root) for root in search_roots)
        if matches:
            candidate_text = "\n".join(f"- {path}" for path in matches[:10])
            raise FileNotFoundError(
                f"Could not choose a unique dataset file for --data {data_path!r}.\n"
                f"Found multiple HDF5 candidates:\n{candidate_text}\n"
                f"Please rerun with --data PATH using the correct file."
            )

        raise FileNotFoundError(
            f"USPS dataset not found: {data_path}. Searched these locations: {searched}.\n"
            f"Put usps.h5 in the homework folder, or rerun with --data PATH."
        )

    def load_usps_h5(self, path: str) -> DatasetBundle:
        with h5py.File(path, "r") as handle:
            train_images = np.array(handle["train"]["data"])
            train_labels = np.array(handle["train"]["target"])
            test_images = np.array(handle["test"]["data"])
            test_labels = np.array(handle["test"]["target"])

        return DatasetBundle(
            train_images=normalize_images(ensure_2d_images(train_images)),
            train_labels=train_labels.astype(np.int64).reshape(-1),
            test_images=normalize_images(ensure_2d_images(test_images)),
            test_labels=test_labels.astype(np.int64).reshape(-1),
        )

    def load_usps_torchvision(self, root: str) -> DatasetBundle:
        train_set = USPS(root=root, train=True, download=True)
        test_set = USPS(root=root, train=False, download=True)

        train_images = np.array([np.array(img, dtype=np.float32) for img, _ in train_set], dtype=np.float32)
        test_images = np.array([np.array(img, dtype=np.float32) for img, _ in test_set], dtype=np.float32)
        train_labels = np.array([label for _, label in train_set], dtype=np.int64)
        test_labels = np.array([label for _, label in test_set], dtype=np.int64)

        return DatasetBundle(
            train_images=normalize_images(ensure_2d_images(train_images)),
            train_labels=train_labels,
            test_images=normalize_images(ensure_2d_images(test_images)),
            test_labels=test_labels,
        )

    def load_usps_dataset(self) -> DatasetBundle:
        try:
            data_path = self.resolve_data_path(self.config.data.data_path)
            print(f"Loading USPS dataset from HDF5: {data_path}")
            return self.load_usps_h5(str(data_path))
        except FileNotFoundError as exc:
            if not self.config.data.use_torchvision_fallback:
                raise
            print(exc)
            print(
                f"Falling back to torchvision USPS dataset. Files will be stored under: {self.config.data.usps_root}"
            )
            return self.load_usps_torchvision(self.config.data.usps_root)

    def load_my_digits(self) -> CustomDigitsBundle | None:
        root = Path(self.config.data.my_digits_dir)
        if not root.exists():
            return None

        images: list[np.ndarray] = []
        labels: list[int] = []
        for c in range(NUM_CLASSES):
            class_folder = root / str(c)
            if not class_folder.exists():
                continue
            for image_path in sorted(class_folder.iterdir()):
                if image_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                    image = Image.open(image_path).convert("L")
                    images.append(preprocess_pil_digit(image, invert=self.config.data.invert_my_digits))
                    labels.append(c)

        if not images:
            return None

        return CustomDigitsBundle(
            images=np.stack(images).astype(np.float32),
            labels=np.array(labels, dtype=np.int64),
        )

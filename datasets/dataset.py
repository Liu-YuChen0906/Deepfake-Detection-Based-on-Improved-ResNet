import csv
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_MAP = {"real": 0, "fake": 1}


class DeepfakeDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform=None,
        annotation_file: Optional[str] = None,
        samples: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = list(samples) if samples is not None else self._build_samples(annotation_file)

        if not self.samples:
            raise ValueError(
                f"No images found for split='{split}'. "
                f"Expected {self.root_dir / split / 'real'} and {self.root_dir / split / 'fake'}."
            )

    def _build_samples(self, annotation_file: Optional[str]) -> List[Tuple[str, int]]:
        if annotation_file:
            return self._load_from_annotation(annotation_file)
        return self._scan_folder_structure()

    def _load_from_annotation(self, annotation_file: str) -> List[Tuple[str, int]]:
        annotation_path = Path(annotation_file)
        samples = []
        with annotation_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            for row in reader:
                if not row or len(row) < 2:
                    continue
                image_path = row[0].strip()
                label_value = row[1].strip().lower()
                if label_value in {"label", "target", "class"}:
                    continue
                if label_value.isdigit():
                    label = int(label_value)
                elif label_value in LABEL_MAP:
                    label = LABEL_MAP[label_value]
                else:
                    continue
                full_path = Path(image_path)
                if not full_path.is_absolute():
                    full_path = (self.root_dir / image_path).resolve()
                samples.append((str(full_path), label))
        return samples

    def _scan_folder_structure(self) -> List[Tuple[str, int]]:
        split_dir = self.root_dir / self.split
        search_root = split_dir if split_dir.exists() else self.root_dir

        samples = []
        for class_name, label in LABEL_MAP.items():
            class_dir = search_root / class_name
            if not class_dir.exists():
                continue
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.suffix.lower() in IMG_EXTENSIONS and image_path.is_file():
                    samples.append((str(image_path.resolve()), label))
        return samples

    def clone_with_samples(self, samples: Sequence[Tuple[str, int]], transform=None) -> "DeepfakeDataset":
        return DeepfakeDataset(
            root_dir=str(self.root_dir),
            split=self.split,
            transform=transform if transform is not None else self.transform,
            samples=samples,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, float(label), image_path


def create_transforms(image_size: int = 224):
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def split_train_val_samples(
    samples: Sequence[Tuple[str, int]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    rng = random.Random(seed)
    samples = list(samples)
    rng.shuffle(samples)
    val_size = max(1, int(len(samples) * val_ratio))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]
    if not train_samples:
        raise ValueError("Training set is empty after splitting. Please provide more images.")
    return train_samples, val_samples

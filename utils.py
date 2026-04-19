import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from datasets.dataset import create_transforms
from models.model_with_attention import resnet60_cbam, resnet60_se, resnet60_self_attention
from models.resnet import resnet60

CheckpointLike = Union[str, Path, Dict]


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.value = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.value = value
        self.sum += value * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def ensure_dir(path: str) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_model(model_type: str) -> nn.Module:
    model_type = model_type.lower()
    if model_type == "baseline":
        return resnet60(num_classes=1)
    if model_type == "se":
        return resnet60_se(num_classes=1)
    if model_type == "cbam":
        return resnet60_cbam(num_classes=1)
    if model_type in {"self_attention", "sa"}:
        return resnet60_self_attention(num_classes=1)
    raise ValueError(f"Unsupported model type: {model_type}")


def load_checkpoint_file(checkpoint_path: str, device: torch.device) -> Dict:
    return torch.load(checkpoint_path, map_location=device)


def extract_checkpoint_model_type(checkpoint: Dict, fallback: Optional[str] = None) -> Optional[str]:
    if isinstance(checkpoint, dict) and checkpoint.get("model_type"):
        return str(checkpoint["model_type"]).lower()
    return fallback.lower() if fallback is not None else None


def load_checkpoint(model: nn.Module, checkpoint_source: CheckpointLike, device: Optional[torch.device] = None) -> Dict:
    checkpoint = checkpoint_source
    if isinstance(checkpoint_source, (str, Path)):
        if device is None:
            raise ValueError("device must be provided when loading from a checkpoint path")
        checkpoint = load_checkpoint_file(str(checkpoint_source), device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        return checkpoint

    model.load_state_dict(checkpoint)
    return {"state_dict": checkpoint}


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    fallback_model_type: Optional[str] = None,
) -> Tuple[nn.Module, Dict, Optional[str]]:
    checkpoint = load_checkpoint_file(checkpoint_path, device)
    model_type = extract_checkpoint_model_type(checkpoint, fallback=fallback_model_type)
    if model_type is None:
        raise ValueError("Unable to determine model type. Please provide a checkpoint with model_type or set a fallback model type.")

    model = create_model(model_type).to(device)
    checkpoint_meta = load_checkpoint(model, checkpoint)
    model.eval()
    return model, checkpoint_meta, model_type


def compute_binary_metrics(
    probabilities: Sequence[float],
    labels: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    probs = np.array(probabilities, dtype=np.float32).reshape(-1)
    labels = np.array(labels, dtype=np.float32).reshape(-1)
    preds = (probs >= threshold).astype(np.float32)

    tp = float(np.sum((preds == 1) & (labels == 1)))
    tn = float(np.sum((preds == 0) & (labels == 0)))
    fp = float(np.sum((preds == 1) & (labels == 0)))
    fn = float(np.sum((preds == 0) & (labels == 1)))

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def save_rows_to_csv(rows: List[Dict[str, float]], output_path: str) -> None:
    output = Path(output_path)
    ensure_dir(str(output.parent))
    if not rows:
        return
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_row_to_csv(row: Dict[str, float], output_path: str) -> None:
    output = Path(output_path)
    ensure_dir(str(output.parent))
    file_exists = output.exists()
    with output.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def format_results_table(results: Sequence[Dict[str, float]]) -> str:
    if not results:
        return "No results."

    headers = ["model", "accuracy", "precision", "recall", "f1"]
    rows = []
    for item in results:
        rows.append(
            [
                str(item["model"]),
                f"{item['accuracy']:.4f}",
                f"{item['precision']:.4f}",
                f"{item['recall']:.4f}",
                f"{item['f1']:.4f}",
            ]
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def make_line(values: Sequence[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    separator = "-+-".join("-" * width for width in widths)
    lines = [make_line(headers), separator]
    lines.extend(make_line(row) for row in rows)
    return "\n".join(lines)


def save_text(text: str, output_path: str) -> None:
    output = Path(output_path)
    ensure_dir(str(output.parent))
    output.write_text(text, encoding="utf-8")


def save_checkpoint(state: Dict, checkpoint_path: str) -> None:
    checkpoint = Path(checkpoint_path)
    ensure_dir(str(checkpoint.parent))
    torch.save(state, checkpoint)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader,
    criterion: Optional[nn.Module],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    loss_meter = AverageMeter()
    all_probs = []
    all_labels = []

    for images, labels, _ in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.float32).unsqueeze(1)

        logits = model(images)
        probabilities = torch.sigmoid(logits)
        if criterion is not None:
            loss = criterion(logits, labels)
            loss_meter.update(loss.item(), images.size(0))

        all_probs.extend(probabilities.squeeze(1).cpu().numpy().tolist())
        all_labels.extend(labels.squeeze(1).cpu().numpy().tolist())

    metrics = compute_binary_metrics(all_probs, all_labels)
    metrics["loss"] = loss_meter.avg if criterion is not None else 0.0
    return metrics


def preprocess_pil_image(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    _, eval_transform = create_transforms(image_size=image_size)
    tensor = eval_transform(image.convert("RGB")).unsqueeze(0)
    return tensor


def load_image_for_gradcam(image_path: str, image_size: int = 224):
    image = Image.open(image_path).convert("RGB")
    input_tensor = preprocess_pil_image(image, image_size=image_size)
    resized = image.resize((image_size, image_size))
    image_np = np.array(resized).astype(np.float32) / 255.0
    return image, input_tensor, image_np


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probability = torch.sigmoid(logits)[0, 0].item()

        if target_class is None:
            target_class = int(probability >= 0.5)

        score = logits[:, 0] if target_class == 1 else -logits[:, 0]
        score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / max(cam.max(), 1e-8)
        return cam

    def release(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def overlay_cam_on_image(image_rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = heatmap * 0.4 + image_rgb * 0.6
    overlay = np.clip(overlay, 0.0, 1.0)
    return (overlay * 255).astype(np.uint8)


def get_target_layer(model: nn.Module) -> nn.Module:
    if hasattr(model, "backbone"):
        return model.backbone.layer4[-1].conv3
    return model.layer4[-1].conv3


def generate_gradcam(
    model: nn.Module,
    image_path: str,
    output_path: str,
    device: torch.device,
    image_size: int = 224,
    target_class: Optional[int] = None,
) -> str:
    _, input_tensor, image_np = load_image_for_gradcam(image_path, image_size=image_size)
    input_tensor = input_tensor.to(device)
    gradcam = GradCAM(model, get_target_layer(model))
    try:
        cam = gradcam(input_tensor, target_class=target_class)
    finally:
        gradcam.release()

    overlay = overlay_cam_on_image(image_np, cam)
    output = Path(output_path)
    ensure_dir(str(output.parent))
    cv2.imwrite(str(output), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return str(output)
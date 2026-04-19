import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset import DeepfakeDataset, create_transforms, split_train_val_samples
from utils import (
    AverageMeter,
    append_row_to_csv,
    create_model,
    ensure_dir,
    evaluate_model,
    save_checkpoint,
    set_seed,
)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    loss_meter = AverageMeter()
    probabilities = []
    labels_list = []

    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels, _ in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.float32).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        probs = torch.sigmoid(logits)
        probabilities.extend(probs.squeeze(1).detach().cpu().numpy().tolist())
        labels_list.extend(labels.squeeze(1).detach().cpu().numpy().tolist())

        loss_meter.update(loss.item(), images.size(0))
        progress_bar.set_postfix(loss=f"{loss_meter.avg:.4f}")

    from utils import compute_binary_metrics

    metrics = compute_binary_metrics(probabilities, labels_list)
    metrics["loss"] = loss_meter.avg
    return metrics


def build_datasets(args):
    train_transform, eval_transform = create_transforms(args.image_size)

    train_dataset = DeepfakeDataset(
        root_dir=args.data_dir,
        split="train",
        transform=train_transform,
        annotation_file=args.train_annotation,
    )

    val_annotation = args.val_annotation
    val_split_dir = Path(args.data_dir) / "val"
    if val_annotation or val_split_dir.exists():
        val_dataset = DeepfakeDataset(
            root_dir=args.data_dir,
            split="val",
            transform=eval_transform,
            annotation_file=val_annotation,
        )
    else:
        train_samples, val_samples = split_train_val_samples(
            train_dataset.samples,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        train_dataset = train_dataset.clone_with_samples(train_samples, transform=train_transform)
        val_dataset = train_dataset.clone_with_samples(val_samples, transform=eval_transform)

    return train_dataset, val_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train deepfake detection models.")
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset root directory.")
    parser.add_argument("--train_annotation", type=str, default=None, help="Optional CSV for train split.")
    parser.add_argument("--val_annotation", type=str, default=None, help="Optional CSV for val split.")
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "se", "cbam", "self_attention"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--experiment_name", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    experiment_name = args.experiment_name or f"resnet60_{args.model}"
    save_dir = ensure_dir(args.save_dir)
    best_model_path = save_dir / f"{experiment_name}_best.pth"
    train_dataset, val_dataset = build_datasets(args)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = create_model(args.model).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_f1 = -1.0
    log_path = save_dir / f"{experiment_name}_train_log.csv"

    print(f"Using device: {device}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate_model(model, val_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "train_accuracy": round(train_metrics["accuracy"], 6),
            "train_precision": round(train_metrics["precision"], 6),
            "train_recall": round(train_metrics["recall"], 6),
            "train_f1": round(train_metrics["f1"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "val_precision": round(val_metrics["precision"], 6),
            "val_recall": round(val_metrics["recall"], 6),
            "val_f1": round(val_metrics["f1"], 6),
        }
        append_row_to_csv(row, str(log_path))

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['f1']:.4f}"
        )

        checkpoint_state = {
            "epoch": epoch,
            "model_type": args.model,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
        }
        save_checkpoint(checkpoint_state, str(save_dir / f"{experiment_name}_last.pth"))

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            save_checkpoint(checkpoint_state, str(best_model_path))
            print(f"Best model updated: F1={best_f1:.4f}")

    print(f"Training finished. Best model: {best_model_path}")
    print(f"Training log saved to: {log_path}")


if __name__ == "__main__":
    main()

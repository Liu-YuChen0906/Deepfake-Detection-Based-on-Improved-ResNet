import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.dataset import DeepfakeDataset, create_transforms
from utils import (
    ensure_dir,
    evaluate_model,
    format_results_table,
    generate_gradcam,
    load_model_from_checkpoint,
    save_rows_to_csv,
    save_text,
)


SUPPORTED_MODELS = ["baseline", "se", "cbam", "self_attention"]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained deepfake detection models.")
    parser.add_argument("--data_dir", type=str, default=None, help="Dataset root directory.")
    parser.add_argument("--test_annotation", type=str, default=None, help="Optional CSV for test split.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--model", type=str, default=None, choices=SUPPORTED_MODELS)
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for single model evaluation.")
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="Repeatable, format: display_name:model_type:checkpoint_path",
    )
    parser.add_argument("--output_csv", type=str, default="checkpoints/test_results.csv")
    parser.add_argument("--output_txt", type=str, default="checkpoints/test_results.txt")
    parser.add_argument("--gradcam_image", type=str, default=None, help="Image path for Grad-CAM.")
    parser.add_argument("--gradcam_output", type=str, default="checkpoints/gradcam_result.jpg")
    parser.add_argument("--gradcam_target", type=int, default=None, choices=[0, 1])
    return parser.parse_args()


def parse_experiments(args):
    experiments = []
    for item in args.experiment:
        parts = item.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid experiment format: {item}")
        display_name, model_type, checkpoint_path = parts
        experiments.append(
            {
                "display_name": display_name,
                "model_type": model_type,
                "checkpoint_path": checkpoint_path,
            }
        )

    if not experiments and args.model and args.checkpoint:
        experiments.append(
            {
                "display_name": args.model,
                "model_type": args.model,
                "checkpoint_path": args.checkpoint,
            }
        )

    if not experiments:
        raise ValueError("Please provide either --model + --checkpoint or at least one --experiment.")
    return experiments


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.BCEWithLogitsLoss()
    experiments = parse_experiments(args)
    results = []
    loaded_models = []

    if args.data_dir:
        _, eval_transform = create_transforms(args.image_size)
        test_dataset = DeepfakeDataset(
            root_dir=args.data_dir,
            split="test",
            transform=eval_transform,
            annotation_file=args.test_annotation,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        print(f"Using device: {device}")
        print(f"Test samples: {len(test_dataset)}")
    else:
        test_loader = None

    for item in experiments:
        model, checkpoint_meta, resolved_model_type = load_model_from_checkpoint(
            item["checkpoint_path"],
            device=device,
            fallback_model_type=item["model_type"],
        )
        loaded_models.append((item["display_name"], model))

        if resolved_model_type != item["model_type"].lower():
            print(
                f"Warning: requested model type '{item['model_type']}' does not match checkpoint metadata; "
                f"using '{resolved_model_type}' instead."
            )

        if test_loader is not None:
            metrics = evaluate_model(model, test_loader, criterion, device)
            results.append(
                {
                    "model": item["display_name"],
                    "accuracy": round(metrics["accuracy"], 6),
                    "precision": round(metrics["precision"], 6),
                    "recall": round(metrics["recall"], 6),
                    "f1": round(metrics["f1"], 6),
                }
            )
            print(
                f"{item['display_name']}: "
                f"acc={metrics['accuracy']:.4f}, "
                f"precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, "
                f"f1={metrics['f1']:.4f}"
            )
        elif args.gradcam_image is None:
            print(f"Loaded model {item['display_name']} from {item['checkpoint_path']}")

        if "model_type" in checkpoint_meta:
            print(f"Checkpoint model type: {checkpoint_meta['model_type']}")

    if results:
        table = format_results_table(results)
        print("\nExperiment Comparison")
        print(table)
        save_rows_to_csv(results, args.output_csv)
        save_text(table, args.output_txt)
        print(f"Results saved to: {args.output_csv} and {args.output_txt}")

    if args.gradcam_image:
        first_model_name, first_model = loaded_models[0]
        output_path = generate_gradcam(
            first_model,
            args.gradcam_image,
            args.gradcam_output,
            device=device,
            image_size=args.image_size,
            target_class=args.gradcam_target,
        )
        print(f"Grad-CAM for {first_model_name} saved to: {output_path}")


if __name__ == "__main__":
    ensure_dir("checkpoints")
    main()
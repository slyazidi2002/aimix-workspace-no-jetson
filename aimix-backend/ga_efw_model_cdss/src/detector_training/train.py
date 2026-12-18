#!/usr/bin/env python3
"""
Main entry point for detector training and evaluation.

Usage:
    # Train and evaluate Faster R-CNN (default)
    python train.py --model faster_rcnn

    # Train and evaluate YOLO-ELWNet
    python train.py --model yolo_elwnet

    # Train both models
    python train.py --model both

    # Only evaluate (skip training)
    python train.py --model faster_rcnn --eval-only

    # Custom hyperparameters
    python train.py --model faster_rcnn --epochs 150 --batch-size 4 --lr 0.001
"""
import argparse
import sys
import os

# Ensure the script directory is in the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import TrainConfig
from trainer import train, test


def parse_args():
    parser = argparse.ArgumentParser(description="Train & evaluate object detectors")
    parser.add_argument(
        "--model", type=str, default="faster_rcnn",
        choices=["faster_rcnn", "reduced_faster_rcnn", "yolo_elwnet", "both"],
        help="Model to train: faster_rcnn, reduced_faster_rcnn (adds a 1x1 "
             "channel-reduction neck - see models/faster_rcnn.py), yolo_elwnet, or both",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Head (RPN+ROI) learning rate")
    parser.add_argument("--backbone-lr-ratio", type=float, default=0.1,
                         help="Backbone-tail LR = --lr * this ratio (faster_rcnn only)")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Linear LR warmup epochs")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Cosine schedule eta_min")
    parser.add_argument("--val-every", type=int, default=10, help="Validate every N epochs")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--eval-only", action="store_true", help="Only run evaluation")
    parser.add_argument("--skip-test", action="store_true",
                         help="Skip the final test-set evaluation (e.g. for LR grid-search trials, "
                              "so the test set stays untouched until a final model is chosen)")
    parser.add_argument("--results-dir", type=str, default=None,
                         help="Override output directory (default: TrainConfig's own default, "
                              "results/detector-results - use a distinct dir per run to avoid collisions)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (reproducibility)")
    return parser.parse_args()


def run_model(model_name: str, args):
    """Run training and evaluation for a single model."""
    kwargs = dict(
        model_name=model_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=args.lr,
        backbone_lr_ratio=args.backbone_lr_ratio,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        val_every_n_epochs=args.val_every,
        patience=args.patience,
        device=args.device,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    if args.results_dir:
        kwargs["results_dir"] = args.results_dir
    cfg = TrainConfig(**kwargs)

    if not args.eval_only:
        train(cfg)

    if args.skip_test:
        return None

    test_metrics = test(cfg)
    return test_metrics


def main():
    args = parse_args()

    models_to_run = []
    if args.model == "both":
        models_to_run = ["faster_rcnn", "yolo_elwnet"]
    else:
        models_to_run = [args.model]

    results = {}
    for model_name in models_to_run:
        print(f"\n{'#'*60}")
        print(f"#  {model_name.upper()}")
        print(f"{'#'*60}")
        metrics = run_model(model_name, args)
        results[model_name] = metrics

    # Summary (skipped if any run used --skip-test, since there's no test
    # metrics dict to compare in that case)
    if len(results) > 1 and all(results.values()):
        print(f"\n\n{'='*60}")
        print("  COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"  {'Metric':<15} ", end="")
        for name in results:
            print(f"| {name:<15}", end="")
        print()
        print(f"  {'-'*15} ", end="")
        for _ in results:
            print(f"| {'-'*15}", end="")
        print()
        for metric in ["mAP", "mean_IoU", "precision", "f1"]:
            print(f"  {metric:<15} ", end="")
            for name in results:
                val = results[name].get(metric, 0)
                print(f"| {val:<15.4f}", end="")
            print()


if __name__ == "__main__":
    main()

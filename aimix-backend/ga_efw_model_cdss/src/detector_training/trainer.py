"""
Training loop for Faster R-CNN and YOLO-ELWNet detectors.
"""
import os
import sys
import time
import json
import random
import torch
import numpy as np
from typing import Dict, List, Tuple

from config import TrainConfig, NUM_CLASSES, IDX_TO_LABEL
from dataset import get_dataloader
from evaluator import evaluate_detections
from plotting import plot_losses, plot_detailed_losses, plot_metrics

# Both are torchvision FasterRCNN under the hood (reduced_faster_rcnn just
# adds a channel-reduction neck - see models/faster_rcnn.py), so they share
# every code path below except model construction and the optimizer's
# backbone/head param split.
FRCNN_VARIANTS = {"faster_rcnn", "reduced_faster_rcnn"}


def set_seed(seed: int):
    """Seed random/numpy/torch and force deterministic cudnn, for reproducible
    training runs. Not needed for eval (test()) - no randomness there:
    augment=False dataloaders never touch dataset.py's torch.rand-based
    augmentation paths, and eval-mode forward passes have no dropout."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch_frcnn(model, dataloader, optimizer, device):
    """Train Faster R-CNN for one epoch (model returns loss dict in train mode)."""
    model.train()
    epoch_losses = []

    for images, targets in dataloader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        total_loss = sum(loss_dict.values())

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        loss_vals = {k: v.item() for k, v in loss_dict.items()}
        loss_vals["loss_total"] = total_loss.item()
        epoch_losses.append(loss_vals)

    # Average losses
    avg = {}
    for k in epoch_losses[0]:
        avg[k] = np.mean([d[k] for d in epoch_losses])
    return avg


def train_one_epoch_yolo(model, criterion, dataloader, optimizer, device):
    """Train YOLO-ELWNet for one epoch."""
    model.train()
    epoch_losses = []

    for images, targets in dataloader:
        images = torch.stack(images).to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        predictions = model(images)
        loss, loss_dict = criterion(predictions, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        epoch_losses.append(loss_dict)

    avg = {}
    for k in epoch_losses[0]:
        avg[k] = np.mean([d[k] for d in epoch_losses])
    return avg


@torch.no_grad()
def validate_frcnn(model, dataloader, device, score_threshold: float = 0.5):
    """Validate Faster R-CNN: compute loss and detection metrics."""
    model.train()  # Need train mode to get losses
    val_losses = []

    for images, targets in dataloader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        total_loss = sum(loss_dict.values())
        loss_vals = {k: v.item() for k, v in loss_dict.items()}
        loss_vals["loss_total"] = total_loss.item()
        val_losses.append(loss_vals)

    # Now get predictions in eval mode
    model.eval()
    all_preds = []
    all_targets = []

    for images, targets in dataloader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out in outputs:
            all_preds.append({k: v.cpu() for k, v in out.items()})
        for t in targets:
            all_targets.append({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in t.items()})

    avg_loss = {}
    for k in val_losses[0]:
        avg_loss[k] = np.mean([d[k] for d in val_losses])

    metrics = evaluate_detections(
        all_preds, all_targets,
        iou_threshold=0.5,
        num_classes=NUM_CLASSES - 1,  # foreground classes
        score_threshold=score_threshold,
    )

    return avg_loss, metrics


@torch.no_grad()
def validate_yolo(model, criterion, dataloader, device, score_threshold: float = 0.5):
    """Validate YOLO-ELWNet: compute loss and detection metrics."""
    from models.yolo_elwnet import decode_yolo_predictions

    model.eval()
    val_losses = []
    all_preds = []
    all_targets = []

    for images, targets in dataloader:
        images = torch.stack(images).to(device)
        targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]

        predictions = model(images)

        # Compute loss
        loss, loss_dict = criterion(predictions, targets_dev)
        val_losses.append(loss_dict)

        # Decode predictions
        decoded = decode_yolo_predictions(
            predictions,
            model.anchors,
            model.strides,
            model.num_classes,
            img_size=images.shape[-1],
            conf_thresh=0.25,
            nms_thresh=0.45,
        )

        for d in decoded:
            all_preds.append({k: v.cpu() for k, v in d.items()})
        for t in targets:
            all_targets.append(t)

    avg_loss = {}
    for k in val_losses[0]:
        avg_loss[k] = np.mean([d[k] for d in val_losses])

    metrics = evaluate_detections(
        all_preds, all_targets,
        iou_threshold=0.5,
        num_classes=NUM_CLASSES - 1,
        score_threshold=score_threshold,
    )

    return avg_loss, metrics


def train(cfg: TrainConfig):
    """
    Main training function.

    Args:
        cfg: Training configuration.
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training {cfg.model_name.upper()} detector")
    print(f"  Device: {device}")
    print(f"  Seed: {cfg.seed}")
    print(f"  Epochs: {cfg.num_epochs}, Batch size: {cfg.batch_size}")
    print(f"  Val every {cfg.val_every_n_epochs} epochs")
    print(f"{'='*60}\n")

    # Results subdirectory for this model
    model_results_dir = os.path.join(cfg.results_dir, cfg.model_name)
    os.makedirs(model_results_dir, exist_ok=True)

    # DataLoaders
    from config import TRAIN_JSON, VAL_JSON
    train_loader = get_dataloader(
        TRAIN_JSON, batch_size=cfg.batch_size, shuffle=True,
        augment=True, image_size=cfg.image_size, num_workers=cfg.num_workers,
    )
    val_loader = get_dataloader(
        VAL_JSON, batch_size=cfg.batch_size, shuffle=False,
        augment=False, image_size=cfg.image_size, num_workers=cfg.num_workers,
    )

    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Val samples:   {len(val_loader.dataset)}")

    # Build model
    criterion = None
    if cfg.model_name == "faster_rcnn":
        from models.faster_rcnn import build_faster_rcnn
        model = build_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=True)
    elif cfg.model_name == "reduced_faster_rcnn":
        from models.faster_rcnn import build_reduced_faster_rcnn
        model = build_reduced_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=True)
    elif cfg.model_name == "yolo_elwnet":
        from models.yolo_elwnet import build_yolo_elwnet, YOLOLoss
        model = build_yolo_elwnet(num_classes=NUM_CLASSES - 1)  # YOLO: fg classes only
        criterion = YOLOLoss(
            num_classes=NUM_CLASSES - 1,
            img_size=cfg.image_size[0],
        )
    else:
        raise ValueError(f"Unknown model: {cfg.model_name}")

    model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {n_params:,}")

    # Optimizer: faster_rcnn/reduced_faster_rcnn get two param groups - the
    # still-trainable, pretrained backbone body at head_lr * backbone_lr_ratio
    # (gentle fine-tuning), and everything freshly initialized (RPN, ROI
    # heads, and - for reduced_faster_rcnn - the neck) at the full head_lr.
    # Identified by object identity rather than name prefix, so this works
    # for both variants without depending on reduced_faster_rcnn's extra
    # ".body"/".neck" nesting: plain faster_rcnn's backbone has no `.body`
    # attribute, so pretrained_body just falls back to the backbone itself.
    # yolo_elwnet isn't split (out of scope this round) - single group at head_lr.
    if cfg.model_name in FRCNN_VARIANTS:
        pretrained_body = model.backbone.body if hasattr(model.backbone, "body") else model.backbone
        body_param_ids = {id(p) for p in pretrained_body.parameters()}
        backbone_params = [p for p in model.parameters() if id(p) in body_param_ids and p.requires_grad]
        head_params = [p for p in model.parameters() if id(p) not in body_param_ids and p.requires_grad]
        optimizer = torch.optim.SGD(
            [
                {"params": backbone_params, "lr": cfg.head_lr * cfg.backbone_lr_ratio},
                {"params": head_params, "lr": cfg.head_lr},
            ],
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(
            trainable_params,
            lr=cfg.head_lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )

    # Schedule: short linear warmup (heads start from random init), then
    # cosine decay to min_lr. Each param group decays on the same relative
    # curve from its own base LR, so the head/backbone ratio holds throughout.
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=cfg.warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.num_epochs - cfg.warmup_epochs), eta_min=cfg.min_lr,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_epochs],
    )

    # Training history
    train_loss_history = []
    val_loss_history = []
    val_epochs = []
    metrics_history = []
    best_mAP = 0.0
    best_epoch = 0
    patience_counter = 0

    print("\n  Starting training...\n")

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()

        # Train one epoch
        if cfg.model_name in FRCNN_VARIANTS:
            train_loss = train_one_epoch_frcnn(model, train_loader, optimizer, device)
        else:
            train_loss = train_one_epoch_yolo(model, criterion, train_loader, optimizer, device)

        scheduler.step()
        train_loss_history.append(train_loss)
        elapsed = time.time() - t0

        lrs = scheduler.get_last_lr()
        lr_str = f"{lrs[0]:.6f}" if len(lrs) == 1 else f"backbone={lrs[0]:.6f} head={lrs[1]:.6f}"
        print(
            f"  Epoch {epoch:3d}/{cfg.num_epochs} | "
            f"Train Loss: {train_loss['loss_total']:.4f} | "
            f"LR: {lr_str} | "
            f"Time: {elapsed:.1f}s"
        )

        # Validation
        if epoch % cfg.val_every_n_epochs == 0 or epoch == cfg.num_epochs:
            print(f"\n  --- Validation at epoch {epoch} ---")

            if cfg.model_name in FRCNN_VARIANTS:
                val_loss, metrics = validate_frcnn(model, val_loader, device, score_threshold=cfg.eval_score_threshold)
            else:
                val_loss, metrics = validate_yolo(model, criterion, val_loader, device, score_threshold=cfg.eval_score_threshold)

            val_loss_history.append(val_loss)
            val_epochs.append(epoch)
            metrics_history.append(metrics)

            print(f"  Val Loss: {val_loss['loss_total']:.4f}")
            print(f"  mAP@0.5: {metrics['mAP']:.4f} | "
                  f"IoU: {metrics['mean_IoU']:.4f} | "
                  f"Prec: {metrics['precision']:.4f} | "
                  f"F1: {metrics['f1']:.4f}")

            # Per-class results
            for cls_id, cls_metrics in metrics["per_class"].items():
                cls_name = IDX_TO_LABEL.get(cls_id, f"cls_{cls_id}")
                print(f"    {cls_name:>10s}: AP={cls_metrics['ap']:.3f} "
                      f"P={cls_metrics['precision']:.3f} "
                      f"R={cls_metrics['recall']:.3f} "
                      f"F1={cls_metrics['f1']:.3f}")

            # Save best model
            if metrics["mAP"] > best_mAP:
                best_mAP = metrics["mAP"]
                best_epoch = epoch
                patience_counter = 0
                save_path = os.path.join(model_results_dir, f"best_{cfg.model_name}.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "mAP": best_mAP,
                    "metrics": metrics,
                    "config": cfg.__dict__,
                }, save_path)
                print(f"  >>> New best model saved (mAP={best_mAP:.4f}) <<<")
            else:
                patience_counter += cfg.val_every_n_epochs

            print()

            # Early stopping
            if patience_counter >= cfg.patience:
                print(f"  Early stopping at epoch {epoch} (no improvement for {cfg.patience} epochs)")
                break

    # Save final model
    final_path = os.path.join(model_results_dir, f"final_{cfg.model_name}.pth")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg.__dict__,
    }, final_path)

    # Lightweight summary for comparing runs (e.g. an LR grid search) without
    # loading a full checkpoint's state dict just to read one scalar.
    summary_path = os.path.join(model_results_dir, "train_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "best_val_mAP": best_mAP,
            "best_epoch": best_epoch,
            "head_lr": cfg.head_lr,
            "backbone_lr": cfg.head_lr * cfg.backbone_lr_ratio,
        }, f, indent=2)

    # Plot losses
    train_totals = [d["loss_total"] for d in train_loss_history]
    val_totals = [d["loss_total"] for d in val_loss_history]

    plot_losses(
        train_totals, val_totals, val_epochs,
        save_path=os.path.join(model_results_dir, "loss_curve.png"),
        title=f"{cfg.model_name.upper()} - Training & Validation Loss",
    )

    plot_detailed_losses(
        train_loss_history, val_loss_history, val_epochs,
        save_path=os.path.join(model_results_dir, "loss_components.png"),
        model_name=cfg.model_name.upper(),
    )

    plot_metrics(
        metrics_history, val_epochs,
        save_path=os.path.join(model_results_dir, "val_metrics.png"),
        model_name=cfg.model_name.upper(),
    )

    print(f"\n  Training complete. Best mAP={best_mAP:.4f} at epoch {best_epoch}")
    print(f"  Results saved to {model_results_dir}")

    return model, best_mAP, best_epoch


@torch.no_grad()
def test(cfg: TrainConfig):
    """
    Load the best model and evaluate on the test set.
    """
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model_results_dir = os.path.join(cfg.results_dir, cfg.model_name)

    print(f"\n{'='*60}")
    print(f"  Evaluating {cfg.model_name.upper()} on test set")
    print(f"{'='*60}\n")

    # Load best model
    ckpt_path = os.path.join(model_results_dir, f"best_{cfg.model_name}.pth")
    if not os.path.exists(ckpt_path):
        print(f"  No best model found at {ckpt_path}, using final model...")
        ckpt_path = os.path.join(model_results_dir, f"final_{cfg.model_name}.pth")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    if cfg.model_name == "faster_rcnn":
        from models.faster_rcnn import build_faster_rcnn
        model = build_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=False)
    elif cfg.model_name == "reduced_faster_rcnn":
        from models.faster_rcnn import build_reduced_faster_rcnn
        model = build_reduced_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=False)
    elif cfg.model_name == "yolo_elwnet":
        from models.yolo_elwnet import build_yolo_elwnet
        model = build_yolo_elwnet(num_classes=NUM_CLASSES - 1)
    else:
        raise ValueError(f"Unknown model: {cfg.model_name}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"  Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")

    # Test dataloader
    from config import TEST_JSON
    test_loader = get_dataloader(
        TEST_JSON, batch_size=cfg.batch_size, shuffle=False,
        augment=False, image_size=cfg.image_size, num_workers=cfg.num_workers,
    )
    print(f"  Test samples: {len(test_loader.dataset)}")

    # Collect predictions
    all_preds = []
    all_targets = []

    if cfg.model_name in FRCNN_VARIANTS:
        for images, targets in test_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)
            for out in outputs:
                all_preds.append({k: v.cpu() for k, v in out.items()})
            for t in targets:
                all_targets.append(t)
    else:
        from models.yolo_elwnet import decode_yolo_predictions
        for images, targets in test_loader:
            images = torch.stack(images).to(device)
            predictions = model(images)
            decoded = decode_yolo_predictions(
                predictions, model.anchors, model.strides,
                model.num_classes, img_size=images.shape[-1],
                conf_thresh=0.25, nms_thresh=0.45,
            )
            for d in decoded:
                all_preds.append({k: v.cpu() for k, v in d.items()})
            for t in targets:
                all_targets.append(t)

    # Evaluate
    metrics = evaluate_detections(
        all_preds, all_targets,
        iou_threshold=0.5,
        num_classes=NUM_CLASSES - 1,
        score_threshold=cfg.eval_score_threshold,
    )

    print(f"\n  Test Results:")
    print(f"  {'='*40}")
    print(f"  mAP@0.5:    {metrics['mAP']:.4f}")
    print(f"  Mean IoU:    {metrics['mean_IoU']:.4f}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  Recall:      {metrics['recall']:.4f}")
    print(f"  F1 Score:    {metrics['f1']:.4f}")
    print(f"  {'='*40}")

    for cls_id, cls_metrics in metrics["per_class"].items():
        cls_name = IDX_TO_LABEL.get(cls_id, f"cls_{cls_id}")
        print(f"    {cls_name:>10s}: AP={cls_metrics['ap']:.3f} "
              f"P={cls_metrics['precision']:.3f} "
              f"R={cls_metrics['recall']:.3f} "
              f"F1={cls_metrics['f1']:.3f}")

    # Save test metrics
    results_path = os.path.join(model_results_dir, "test_metrics.json")
    # Convert numpy values to Python floats for JSON
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj

    with open(results_path, "w") as f:
        json.dump(convert(metrics), f, indent=2)
    print(f"\n  Test metrics saved to {results_path}")

    return metrics

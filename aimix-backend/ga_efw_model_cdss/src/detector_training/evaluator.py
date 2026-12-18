"""
Evaluation metrics for object detection: mAP, IoU, Precision, F1.
"""
import torch
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple


def compute_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes (xyxy format).

    Args:
        box1: [N, 4]
        box2: [M, 4]
    Returns:
        iou: [N, M]
    """
    x1 = torch.max(box1[:, 0].unsqueeze(1), box2[:, 0].unsqueeze(0))
    y1 = torch.max(box1[:, 1].unsqueeze(1), box2[:, 1].unsqueeze(0))
    x2 = torch.min(box1[:, 2].unsqueeze(1), box2[:, 2].unsqueeze(0))
    y2 = torch.min(box1[:, 3].unsqueeze(1), box2[:, 3].unsqueeze(0))

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    union = area1.unsqueeze(1) + area2.unsqueeze(0) - inter
    iou = inter / (union + 1e-6)
    return iou


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Compute Average Precision using the 11-point interpolation method.
    """
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        prec_at_recall = precisions[recalls >= t]
        if len(prec_at_recall) > 0:
            ap += prec_at_recall.max()
    return ap / 11.0


def evaluate_detections(
    all_predictions: List[Dict],
    all_targets: List[Dict],
    iou_threshold: float = 0.5,
    num_classes: int = 5,
    score_threshold: float = 0.5,
) -> Dict:
    """
    Compute mAP, mean IoU, Precision, Recall, F1 across all images.

    Args:
        all_predictions: list of dicts with 'boxes', 'scores', 'labels'
        all_targets: list of dicts with 'boxes', 'labels'
        iou_threshold: IoU threshold for matching
        num_classes: number of foreground classes
        score_threshold: minimum confidence for a detection to count toward
            precision/recall/F1 ("operating point" metrics). AP is unaffected -
            it's computed from the full ranked detection list, as usual.
            Faster R-CNN's default postprocessing keeps every box scoring
            above 0.05, so without this filter precision/recall/F1 are
            dominated by a flood of low-confidence boxes.

    Returns:
        Dictionary with per-class and overall metrics.
    """
    # Collect per-class detections
    class_detections = defaultdict(list)   # cls -> [(score, is_tp, iou_val)]
    class_num_gt = defaultdict(int)        # cls -> count of GT boxes
    all_ious = []

    for pred, target in zip(all_predictions, all_targets):
        pred_boxes = pred["boxes"]
        pred_scores = pred["scores"]
        pred_labels = pred["labels"]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        if isinstance(pred_boxes, torch.Tensor):
            pred_boxes = pred_boxes.cpu()
            pred_scores = pred_scores.cpu()
            pred_labels = pred_labels.cpu()
        if isinstance(gt_boxes, torch.Tensor):
            gt_boxes = gt_boxes.cpu()
            gt_labels = gt_labels.cpu()

        for cls_id in range(1, num_classes + 1):
            gt_mask = gt_labels == cls_id
            pred_mask = pred_labels == cls_id
            gt_cls_boxes = gt_boxes[gt_mask]
            pred_cls_boxes = pred_boxes[pred_mask]
            pred_cls_scores = pred_scores[pred_mask]

            class_num_gt[cls_id] += gt_cls_boxes.shape[0]

            if pred_cls_boxes.shape[0] == 0:
                continue

            if gt_cls_boxes.shape[0] == 0:
                for s in pred_cls_scores:
                    class_detections[cls_id].append((s.item(), False, 0.0))
                continue

            # Sort by score descending
            order = pred_cls_scores.argsort(descending=True)
            pred_cls_boxes = pred_cls_boxes[order]
            pred_cls_scores = pred_cls_scores[order]

            iou_matrix = compute_iou(pred_cls_boxes, gt_cls_boxes)
            gt_matched = set()

            for pi in range(pred_cls_boxes.shape[0]):
                best_iou, best_gi = iou_matrix[pi].max(dim=0)
                best_iou = best_iou.item()
                best_gi = best_gi.item()

                if best_iou >= iou_threshold and best_gi not in gt_matched:
                    class_detections[cls_id].append(
                        (pred_cls_scores[pi].item(), True, best_iou)
                    )
                    gt_matched.add(best_gi)
                    all_ious.append(best_iou)
                else:
                    class_detections[cls_id].append(
                        (pred_cls_scores[pi].item(), False, best_iou)
                    )

    # Compute per-class AP, Precision, Recall, F1
    per_class = {}
    aps = []

    for cls_id in range(1, num_classes + 1):
        dets = class_detections[cls_id]
        n_gt = class_num_gt[cls_id]

        if n_gt == 0 and len(dets) == 0:
            per_class[cls_id] = {"ap": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
            aps.append(1.0)
            continue

        if n_gt == 0:
            per_class[cls_id] = {"ap": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
            aps.append(0.0)
            continue

        # Sort detections by score descending
        dets.sort(key=lambda x: x[0], reverse=True)

        tp = np.zeros(len(dets))
        fp = np.zeros(len(dets))

        for i, (score, is_tp, iou_val) in enumerate(dets):
            if is_tp:
                tp[i] = 1
            else:
                fp[i] = 1

        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)

        recalls = tp_cumsum / n_gt
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)

        ap = compute_ap(recalls, precisions)

        # Overall precision/recall/F1 at a fixed confidence operating point
        # (matches are unaffected by dropping lower-scoring detections, since
        # matching already proceeded strictly in descending score order).
        dets_at_thresh = [d for d in dets if d[0] >= score_threshold]
        total_tp = sum(1 for _, is_tp, _ in dets_at_thresh if is_tp)
        total_fp = sum(1 for _, is_tp, _ in dets_at_thresh if not is_tp)
        precision = total_tp / (total_tp + total_fp + 1e-6)
        recall = total_tp / (n_gt + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)

        per_class[cls_id] = {
            "ap": ap,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        aps.append(ap)

    # Aggregate metrics
    mAP = np.mean(aps) if aps else 0.0
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    mean_precision = np.mean([v["precision"] for v in per_class.values()])
    mean_recall = np.mean([v["recall"] for v in per_class.values()])
    mean_f1 = np.mean([v["f1"] for v in per_class.values()])

    return {
        "mAP": float(mAP),
        "mean_IoU": float(mean_iou),
        "precision": float(mean_precision),
        "recall": float(mean_recall),
        "f1": float(mean_f1),
        "per_class": per_class,
    }

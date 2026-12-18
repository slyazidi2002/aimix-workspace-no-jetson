"""
YOLO-ELWNet: Enhanced Lightweight Network for YOLO-style object detection.

A custom lightweight single-stage detector inspired by YOLOv3-tiny architecture
with an Enhanced Lightweight Network (ELWNet) backbone using:
- Depthwise separable convolutions
- Squeeze-and-Excitation (SE) attention blocks
- Feature Pyramid Network (FPN) neck for multi-scale detection
- YOLO detection head with anchor-based predictions

Designed for efficient inference on medical ultrasound images.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as torchF


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution: depthwise + pointwise."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size, stride, padding, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ELWBlock(nn.Module):
    """Enhanced Lightweight block: DSConv + SE + residual."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = DepthwiseSeparableConv(in_ch, out_ch, stride=stride)
        self.se = SEBlock(out_ch)
        self.use_residual = (stride == 1 and in_ch == out_ch)

    def forward(self, x):
        out = self.conv(x)
        out = self.se(out)
        if self.use_residual:
            out = out + x
        return out


# ---------------------------------------------------------------------------
# ELWNet Backbone
# ---------------------------------------------------------------------------

class ELWNetBackbone(nn.Module):
    """
    Lightweight backbone producing three feature maps at strides 8, 16, 32.
    """

    def __init__(self, in_channels=3):
        super().__init__()
        # Stem: 3 -> 32, stride 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        # Stage 1: 32 -> 64, stride 2  (total stride 4)
        self.stage1 = nn.Sequential(
            ELWBlock(32, 64, stride=2),
            ELWBlock(64, 64),
        )
        # Stage 2: 64 -> 128, stride 2  (total stride 8)
        self.stage2 = nn.Sequential(
            ELWBlock(64, 128, stride=2),
            ELWBlock(128, 128),
        )
        # Stage 3: 128 -> 256, stride 2  (total stride 16)
        self.stage3 = nn.Sequential(
            ELWBlock(128, 256, stride=2),
            ELWBlock(256, 256),
        )
        # Stage 4: 256 -> 512, stride 2  (total stride 32)
        self.stage4 = nn.Sequential(
            ELWBlock(256, 512, stride=2),
            ELWBlock(512, 512),
        )

    def forward(self, x):
        x = self.stem(x)       # stride 2
        x = self.stage1(x)     # stride 4
        c3 = self.stage2(x)    # stride 8,  128 ch
        c4 = self.stage3(c3)   # stride 16, 256 ch
        c5 = self.stage4(c4)   # stride 32, 512 ch
        return c3, c4, c5


# ---------------------------------------------------------------------------
# FPN Neck
# ---------------------------------------------------------------------------

class FPNNeck(nn.Module):
    """Simple Feature Pyramid Network neck."""

    def __init__(self, c3_ch=128, c4_ch=256, c5_ch=512, out_ch=128):
        super().__init__()
        self.lat5 = nn.Conv2d(c5_ch, out_ch, 1)
        self.lat4 = nn.Conv2d(c4_ch, out_ch, 1)
        self.lat3 = nn.Conv2d(c3_ch, out_ch, 1)

        self.smooth5 = DepthwiseSeparableConv(out_ch, out_ch)
        self.smooth4 = DepthwiseSeparableConv(out_ch, out_ch)
        self.smooth3 = DepthwiseSeparableConv(out_ch, out_ch)

    def forward(self, c3, c4, c5):
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + torchF.interpolate(p5, size=c4.shape[2:], mode="nearest")
        p3 = self.lat3(c3) + torchF.interpolate(p4, size=c3.shape[2:], mode="nearest")

        p5 = self.smooth5(p5)
        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        return p3, p4, p5  # stride 8, 16, 32


# ---------------------------------------------------------------------------
# YOLO Detection Head
# ---------------------------------------------------------------------------

class YOLOHead(nn.Module):
    """
    YOLO-style detection head for a single feature-map scale.
    Predicts (tx, ty, tw, th, objectness, class_scores) per anchor.
    """

    def __init__(self, in_ch, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        out_ch = num_anchors * (5 + num_classes)  # 5 = tx,ty,tw,th,obj
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_ch, in_ch),
            nn.Conv2d(in_ch, out_ch, 1),
        )

    def forward(self, x):
        return self.conv(x)


# ---------------------------------------------------------------------------
# Full YOLO-ELWNet Model
# ---------------------------------------------------------------------------

class YOLOELWNet(nn.Module):
    """
    Complete YOLO-ELWNet detector.

    Anchors are defined per scale (stride 8, 16, 32).
    Output: list of prediction tensors per scale.
    """

    # Default anchors (w, h) in pixels at input resolution 512x512
    DEFAULT_ANCHORS = [
        [(10, 13), (16, 30), (33, 23)],       # stride 8  (small objects)
        [(30, 61), (62, 45), (59, 119)],       # stride 16 (medium)
        [(116, 90), (156, 198), (373, 326)],   # stride 32 (large)
    ]
    STRIDES = [8, 16, 32]

    def __init__(self, num_classes: int, in_channels: int = 3, anchors=None):
        super().__init__()
        self.num_classes = num_classes  # foreground classes only (no background)
        self.anchors = anchors or self.DEFAULT_ANCHORS
        self.strides = self.STRIDES
        self.num_anchors = len(self.anchors[0])

        self.backbone = ELWNetBackbone(in_channels)
        self.neck = FPNNeck(128, 256, 512, out_ch=128)
        self.heads = nn.ModuleList([
            YOLOHead(128, self.num_anchors, self.num_classes)
            for _ in range(3)
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W]
        Returns:
            raw_preds: list of 3 tensors, each [B, num_anchors*(5+C), Hf, Wf]
        """
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck(c3, c4, c5)
        preds = [
            self.heads[0](p3),  # stride 8
            self.heads[1](p4),  # stride 16
            self.heads[2](p5),  # stride 32
        ]
        return preds


# ---------------------------------------------------------------------------
# YOLO Loss
# ---------------------------------------------------------------------------

class YOLOLoss(nn.Module):
    """
    Multi-scale YOLO loss: objectness + bbox (CIoU) + classification.
    """

    def __init__(self, num_classes, anchors=None, strides=None, img_size=512):
        super().__init__()
        self.num_classes = num_classes
        self.anchors = anchors or YOLOELWNet.DEFAULT_ANCHORS
        self.strides = strides or YOLOELWNet.STRIDES
        self.img_size = img_size
        self.bce_obj = nn.BCEWithLogitsLoss(reduction="mean")
        self.bce_cls = nn.BCEWithLogitsLoss(reduction="mean")
        self.lambda_obj = 1.0
        self.lambda_box = 5.0
        self.lambda_cls = 1.0

    def forward(self, predictions, targets):
        """
        Args:
            predictions: list of 3 tensors [B, A*(5+C), H, W]
            targets: list of dicts with 'boxes' [N,4] (xyxy) and 'labels' [N]
        Returns:
            total_loss, loss_dict
        """
        device = predictions[0].device
        batch_size = predictions[0].shape[0]

        total_obj_loss = torch.tensor(0.0, device=device)
        total_box_loss = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)

        for scale_idx, pred in enumerate(predictions):
            B, _, H, W = pred.shape
            A = len(self.anchors[scale_idx])
            C = self.num_classes
            stride = self.strides[scale_idx]

            # Reshape: [B, A, 5+C, H, W]
            pred = pred.view(B, A, 5 + C, H, W)
            pred = pred.permute(0, 1, 3, 4, 2).contiguous()  # [B, A, H, W, 5+C]

            # Anchor sizes in grid units
            anchor_wh = torch.tensor(
                self.anchors[scale_idx], dtype=torch.float32, device=device
            ) / stride  # [A, 2]

            # Grid offsets
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )

            # Build objectness target and find positive samples
            obj_target = torch.zeros(B, A, H, W, device=device)

            for b in range(B):
                gt_boxes = targets[b]["boxes"]   # [N, 4] xyxy in pixel coords
                gt_labels = targets[b]["labels"]  # [N]
                if gt_boxes.numel() == 0:
                    continue

                for gi in range(gt_boxes.shape[0]):
                    gx1, gy1, gx2, gy2 = gt_boxes[gi]
                    # Center in grid coords
                    cx = ((gx1 + gx2) / 2.0) / stride
                    cy = ((gy1 + gy2) / 2.0) / stride
                    gw = (gx2 - gx1) / stride
                    gh = (gy2 - gy1) / stride

                    # Grid cell
                    gi_x = int(cx.clamp(0, W - 1))
                    gi_y = int(cy.clamp(0, H - 1))

                    # Best matching anchor by IoU of shapes
                    gt_area = gw * gh
                    for ai in range(A):
                        aw, ah = anchor_wh[ai]
                        inter_w = torch.min(gw, aw)
                        inter_h = torch.min(gh, ah)
                        inter = inter_w * inter_h
                        union = gt_area + aw * ah - inter
                        iou = inter / (union + 1e-6)
                        if iou > 0.3:
                            obj_target[b, ai, gi_y, gi_x] = 1.0

                            # Box regression target
                            tx_target = cx - gi_x
                            ty_target = cy - gi_y
                            tw_target = torch.log(gw / (aw + 1e-6) + 1e-6)
                            th_target = torch.log(gh / (ah + 1e-6) + 1e-6)

                            pred_box = pred[b, ai, gi_y, gi_x, :4]
                            tx_pred, ty_pred, tw_pred, th_pred = pred_box[0], pred_box[1], pred_box[2], pred_box[3]

                            box_loss = (
                                torchF.mse_loss(tx_pred.sigmoid(), tx_target, reduction="sum")
                                + torchF.mse_loss(ty_pred.sigmoid(), ty_target, reduction="sum")
                                + torchF.mse_loss(tw_pred, tw_target, reduction="sum")
                                + torchF.mse_loss(th_pred, th_target, reduction="sum")
                            )
                            total_box_loss = total_box_loss + box_loss

                            # Classification loss (one-hot)
                            cls_pred = pred[b, ai, gi_y, gi_x, 5:]
                            cls_target = torch.zeros(C, device=device)
                            label_idx = gt_labels[gi].item() - 1  # 0-indexed for YOLO
                            if 0 <= label_idx < C:
                                cls_target[label_idx] = 1.0
                            total_cls_loss = total_cls_loss + self.bce_cls(cls_pred, cls_target)

            # Objectness loss for this scale
            obj_pred = pred[:, :, :, :, 4]
            total_obj_loss = total_obj_loss + self.bce_obj(obj_pred, obj_target)

        total_loss = (
            self.lambda_obj * total_obj_loss
            + self.lambda_box * total_box_loss / max(batch_size, 1)
            + self.lambda_cls * total_cls_loss / max(batch_size, 1)
        )

        loss_dict = {
            "loss_obj": total_obj_loss.item(),
            "loss_box": total_box_loss.item() / max(batch_size, 1),
            "loss_cls": total_cls_loss.item() / max(batch_size, 1),
            "loss_total": total_loss.item(),
        }
        return total_loss, loss_dict


# ---------------------------------------------------------------------------
# Decode predictions for inference
# ---------------------------------------------------------------------------

def decode_yolo_predictions(
    predictions, anchors, strides, num_classes, img_size=512,
    conf_thresh=0.25, nms_thresh=0.45,
):
    """
    Decode raw YOLO predictions into boxes, scores, labels per image.

    Args:
        predictions: list of 3 tensors [B, A*(5+C), H, W]
        anchors: list of anchor tuples per scale
        strides: list of stride values
        num_classes: number of foreground classes
        img_size: input image size
        conf_thresh: confidence threshold
        nms_thresh: NMS IoU threshold

    Returns:
        List of dicts per image: {"boxes": [M,4], "scores": [M], "labels": [M]}
    """
    device = predictions[0].device
    batch_size = predictions[0].shape[0]
    all_results = []

    for b in range(batch_size):
        all_boxes = []
        all_scores = []
        all_labels = []

        for scale_idx, pred in enumerate(predictions):
            _, _, H, W = pred.shape
            A = len(anchors[scale_idx])
            C = num_classes
            stride = strides[scale_idx]

            p = pred[b].view(A, 5 + C, H, W).permute(0, 2, 3, 1).contiguous()  # [A, H, W, 5+C]

            anchor_wh = torch.tensor(anchors[scale_idx], dtype=torch.float32, device=device)

            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )

            for ai in range(A):
                tx = p[ai, :, :, 0].sigmoid()
                ty = p[ai, :, :, 1].sigmoid()
                tw = p[ai, :, :, 2]
                th = p[ai, :, :, 3]
                obj = p[ai, :, :, 4].sigmoid()
                cls = p[ai, :, :, 5:].sigmoid()

                cx = (grid_x + tx) * stride
                cy = (grid_y + ty) * stride
                bw = anchor_wh[ai, 0] * tw.exp()
                bh = anchor_wh[ai, 1] * th.exp()

                x1 = cx - bw / 2
                y1 = cy - bh / 2
                x2 = cx + bw / 2
                y2 = cy + bh / 2

                # Get class scores * objectness
                for ci in range(C):
                    scores = obj * cls[:, :, ci]
                    mask = scores > conf_thresh
                    if mask.sum() == 0:
                        continue
                    boxes_ci = torch.stack([x1[mask], y1[mask], x2[mask], y2[mask]], dim=1)
                    scores_ci = scores[mask]
                    all_boxes.append(boxes_ci)
                    all_scores.append(scores_ci)
                    all_labels.append(torch.full_like(scores_ci, ci + 1, dtype=torch.int64))

        if len(all_boxes) > 0:
            all_boxes = torch.cat(all_boxes)
            all_scores = torch.cat(all_scores)
            all_labels = torch.cat(all_labels)

            # Clamp boxes
            all_boxes[:, 0::2] = all_boxes[:, 0::2].clamp(0, img_size)
            all_boxes[:, 1::2] = all_boxes[:, 1::2].clamp(0, img_size)

            # NMS per class
            keep_indices = []
            for cls_id in all_labels.unique():
                cls_mask = all_labels == cls_id
                cls_boxes = all_boxes[cls_mask]
                cls_scores = all_scores[cls_mask]
                keep = torchvision_nms(cls_boxes, cls_scores, nms_thresh)
                orig_indices = torch.where(cls_mask)[0][keep]
                keep_indices.append(orig_indices)

            if len(keep_indices) > 0:
                keep_indices = torch.cat(keep_indices)
                all_boxes = all_boxes[keep_indices]
                all_scores = all_scores[keep_indices]
                all_labels = all_labels[keep_indices]
            else:
                all_boxes = torch.zeros((0, 4), device=device)
                all_scores = torch.zeros(0, device=device)
                all_labels = torch.zeros(0, dtype=torch.int64, device=device)
        else:
            all_boxes = torch.zeros((0, 4), device=device)
            all_scores = torch.zeros(0, device=device)
            all_labels = torch.zeros(0, dtype=torch.int64, device=device)

        all_results.append({
            "boxes": all_boxes,
            "scores": all_scores,
            "labels": all_labels,
        })

    return all_results


def torchvision_nms(boxes, scores, iou_threshold):
    """Wrapper for torchvision NMS."""
    import torchvision
    return torchvision.ops.nms(boxes, scores, iou_threshold)


# ---------------------------------------------------------------------------
# Builder function
# ---------------------------------------------------------------------------

def build_yolo_elwnet(num_classes: int) -> YOLOELWNet:
    """
    Build YOLO-ELWNet model.

    Args:
        num_classes: Number of foreground classes (not including background).
    """
    return YOLOELWNet(num_classes=num_classes)

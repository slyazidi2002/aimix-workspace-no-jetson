"""
Dataset and DataLoader for ultrasound bounding box detection.
"""
import json
import math
import os
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as F

from config import DATA_ROOT, LABEL_TO_IDX

# Normalization stats matching the pretrained MobileNetV3-Large backbone
# (torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2.transforms()).
# Applied here (once, in the dataset) rather than relying on FasterRCNN's
# internal default transform, so both Faster R-CNN and YOLO-ELWNet see
# identically normalized inputs. build_faster_rcnn() is configured with
# image_mean=0/image_std=1 to avoid normalizing twice.
MOBILENET_MEAN = [0.485, 0.456, 0.406]
MOBILENET_STD = [0.229, 0.224, 0.225]


def _letterbox_geometry(
    orig_w: int, orig_h: int, target_w: int, target_h: int
) -> Tuple[float, int, int, int, int]:
    """
    Pure scale/pad math for fitting (orig_w, orig_h) into (target_w, target_h)
    preserving aspect ratio, centered. Shared by every letterbox variant
    (training-time exact fit, scale-jitter augmentation, and the tensor-based
    preprocessing used by external inference callers) so they can never drift
    apart from each other.

    Returns (scale, resized_w, resized_h, pad_left, pad_top).
    """
    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = max(1, round(orig_w * scale))
    resized_h = max(1, round(orig_h * scale))
    pad_left = (target_w - resized_w) // 2
    pad_top = (target_h - resized_h) // 2
    return scale, resized_w, resized_h, pad_left, pad_top


def _letterbox(
    image: Image.Image, boxes: List[List[float]], target_size: Tuple[int, int]
) -> Tuple[Image.Image, List[List[float]]]:
    """
    Resize preserving aspect ratio, padding the remainder (letterbox) instead
    of stretching. Boxes are scaled and shifted to match. Exact, deterministic
    fit - used whenever augment=False (val/test/production).
    """
    orig_w, orig_h = image.size
    new_w, new_h = target_size
    scale, resized_w, resized_h, pad_left, pad_top = _letterbox_geometry(
        orig_w, orig_h, new_w, new_h
    )
    image = image.resize((resized_w, resized_h), Image.BILINEAR)

    # Ultrasound frames already have black borders outside the scan cone, so
    # black padding blends in rather than introducing an artificial edge.
    padded = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    padded.paste(image, (pad_left, pad_top))

    scaled_boxes = [
        [
            x1 * scale + pad_left,
            y1 * scale + pad_top,
            x2 * scale + pad_left,
            y2 * scale + pad_top,
        ]
        for x1, y1, x2, y2 in boxes
    ]
    return padded, scaled_boxes


def _scale_jitter_letterbox(
    image: Image.Image,
    boxes: List[List[float]],
    labels: List[int],
    target_size: Tuple[int, int],
    jitter_range: Tuple[float, float] = (0.75, 1.3),
    min_visible_area: float = 0.1,
) -> Tuple[Image.Image, List[List[float]], List[int]]:
    """
    Training-time-only variant of _letterbox with a randomized scale jitter,
    so the model learns to detect objects across a wider range of apparent
    sizes than the training images' native 400-600px resolution range alone
    would produce (production images vary in size; a larger source image gets
    downscaled more to fit 512x512, shrinking the same anatomy relative to
    what the anchors were tuned on - this augmentation covers that gap, plus
    the symmetric "tighter zoom" case).

    jitter < 1: extra padding (simulates a wider FOV / lower effective
    resolution capture). jitter > 1: the resize now overshoots target_size on
    at least one axis, so that axis is cropped back down; the crop offset is
    chosen to keep the union of all boxes fully visible on that axis whenever
    the union fits within the target size, so objects are almost never fully
    cropped away. Boxes are dropped if they still end up mostly cropped out.
    """
    orig_w, orig_h = image.size
    new_w, new_h = target_size
    base_scale, _, _, _, _ = _letterbox_geometry(orig_w, orig_h, new_w, new_h)
    jitter = torch.empty(1).uniform_(*jitter_range).item()
    scale = base_scale * jitter

    resized_w = max(1, round(orig_w * scale))
    resized_h = max(1, round(orig_h * scale))
    resized = image.resize((resized_w, resized_h), Image.BILINEAR)
    scaled_boxes = [
        [x1 * scale, y1 * scale, x2 * scale, y2 * scale] for x1, y1, x2, y2 in boxes
    ]

    def axis_offset(resized_dim: int, target_dim: int, box_lo: float, box_hi: float) -> int:
        if resized_dim <= target_dim:
            # Pad: randomized offset (not just centered) for positional diversity.
            return int(torch.randint(0, target_dim - resized_dim + 1, (1,)).item())
        # Crop: choose crop_start (resized-image coords; offset = -crop_start),
        # keeping the box union fully visible when it fits within target_dim,
        # else centering the crop on the union (unavoidable partial visibility).
        max_crop_start = resized_dim - target_dim
        if box_hi - box_lo <= target_dim:
            lo = max(0, box_hi - target_dim)
            hi = min(max_crop_start, box_lo)
            if lo > hi:  # shouldn't happen, but stay safe
                lo, hi = 0, max_crop_start
        else:
            center = int(round((box_lo + box_hi) / 2.0 - target_dim / 2.0))
            lo = hi = min(max(0, center), max_crop_start)
        crop_start = int(torch.randint(int(lo), int(hi) + 1, (1,)).item())
        return -crop_start

    xs = [c for x1, _, x2, _ in scaled_boxes for c in (x1, x2)] or [0, resized_w]
    ys = [c for _, y1, _, y2 in scaled_boxes for c in (y1, y2)] or [0, resized_h]
    off_x = axis_offset(resized_w, new_w, min(xs), max(xs))
    off_y = axis_offset(resized_h, new_h, min(ys), max(ys))

    canvas = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    src_x0, src_y0 = max(0, -off_x), max(0, -off_y)
    src_x1 = min(resized_w, new_w - off_x)
    src_y1 = min(resized_h, new_h - off_y)
    dst_x0, dst_y0 = max(0, off_x), max(0, off_y)
    region = resized.crop((src_x0, src_y0, src_x1, src_y1))
    canvas.paste(region, (dst_x0, dst_y0))

    final_boxes, final_labels = [], []
    for (x1, y1, x2, y2), label in zip(scaled_boxes, labels):
        orig_area = max(1e-6, (x2 - x1) * (y2 - y1))
        cx1, cy1 = max(0.0, x1 + off_x), max(0.0, y1 + off_y)
        cx2, cy2 = min(new_w, x2 + off_x), min(new_h, y2 + off_y)
        visible_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        if visible_area / orig_area >= min_visible_area:
            final_boxes.append([cx1, cy1, cx2, cy2])
            final_labels.append(label)

    return canvas, final_boxes, final_labels


def preprocess_frame_for_detector(
    image_tensor: torch.Tensor, target_size: Tuple[int, int] = (512, 512)
) -> torch.Tensor:
    """
    Letterbox-pad (exact fit, no jitter) + MobileNetV3-normalize a raw
    [3, H, W] float [0, 1] frame tensor, matching this dataset's own
    eval/test preprocessing exactly. For any external caller that needs to
    feed the trained detector correctly outside of training - e.g.
    src/inference/sweep_inference.py's per-frame video preprocessing, or
    src/selection/embeddings.py's DetectorEmbedder. No box handling, since
    these callers have no ground truth to transform.

    Routes through PIL for the resize (same as _letterbox) rather than
    resizing in tensor space, deliberately - torchvision's tensor-space
    resize (even with antialias=True) doesn't reproduce PIL's bilinear
    resize bit-for-bit, and this function exists specifically to guarantee
    pixel-identical output to what the dataset produced at train time.
    """
    new_w, new_h = target_size
    _, h, w = image_tensor.shape
    _, resized_w, resized_h, pad_left, pad_top = _letterbox_geometry(w, h, new_w, new_h)

    pil_img = F.to_pil_image(image_tensor)
    resized = pil_img.resize((resized_w, resized_h), Image.BILINEAR)
    canvas = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    canvas.paste(resized, (pad_left, pad_top))

    canvas_tensor = F.to_tensor(canvas)
    return F.normalize(canvas_tensor, mean=MOBILENET_MEAN, std=MOBILENET_STD)


def _rotate_boxes(
    boxes: List[List[float]], angle_deg: float, img_w: int, img_h: int
) -> List[List[float]]:
    """
    Recompute axis-aligned boxes to match PIL's Image.rotate(angle_deg) about
    the image center (fillcolor for the exposed corners is handled by the
    caller). Each box becomes the enclosing axis-aligned box of its four
    rotated corners.
    """
    angle = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    cx, cy = img_w / 2.0, img_h / 2.0

    rotated_boxes = []
    for x1, y1, x2, y2 in boxes:
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        xs, ys = [], []
        for x, y in corners:
            dx, dy = x - cx, y - cy
            rx = dx * cos_a + dy * sin_a
            ry = -dx * sin_a + dy * cos_a
            xs.append(rx + cx)
            ys.append(ry + cy)
        rotated_boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return rotated_boxes


class UltrasoundBBoxDataset(Dataset):
    """
    Dataset for ultrasound images with bounding box annotations.

    Each sample: {"label": str, "bbox": [x1,y1,x2,y2], "image_filename": str, "image_path": str}
    Images may have multiple annotations (grouped by image_filename).
    """

    def __init__(
        self,
        annotation_file: str,
        data_root: str = DATA_ROOT,
        image_size: Tuple[int, int] = (512, 512),
        augment: bool = False,
    ):
        self.data_root = data_root
        self.image_size = image_size
        self.augment = augment

        with open(annotation_file, "r") as f:
            annotations = json.load(f)

        # Drop any classes outside the active label map (e.g. "placenta",
        # excluded in config.py for having too few examples).
        annotations = [ann for ann in annotations if ann["label"] in LABEL_TO_IDX]

        # Group annotations by image_path (one image can have multiple bboxes)
        self.image_annotations: Dict[str, List[dict]] = {}
        for ann in annotations:
            img_path = ann["image_path"]
            self.image_annotations.setdefault(img_path, []).append(ann)

        self.image_paths = list(self.image_annotations.keys())

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        rel_path = self.image_paths[idx]
        img_full_path = os.path.join(self.data_root, rel_path)

        # Load image (grayscale -> RGB for pretrained backbones)
        image = Image.open(img_full_path).convert("RGB")
        orig_w, orig_h = image.size

        anns = self.image_annotations[rel_path]
        boxes = [[float(v) for v in ann["bbox"]] for ann in anns]
        labels = [LABEL_TO_IDX[ann["label"]] for ann in anns]

        # Small-angle rotation, done in original image space before resizing
        # so the rotated content isn't distorted by the target aspect ratio.
        if self.augment and torch.rand(1).item() < 0.5:
            angle = torch.empty(1).uniform_(-10, 10).item()
            image = image.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
            boxes = _rotate_boxes(boxes, angle, orig_w, orig_h)
            boxes = [
                [max(0.0, x1), max(0.0, y1), min(orig_w, x2), min(orig_h, y2)]
                for x1, y1, x2, y2 in boxes
            ]

        # Letterbox resize: preserve aspect ratio, pad to target size instead
        # of stretching (stretching distorts anatomical proportions). Training
        # samples get a randomized scale jitter for robustness to production
        # images at sizes/resolutions outside the training set's narrow range;
        # eval/test/production always get the exact, deterministic fit.
        if self.augment:
            image, boxes, labels = _scale_jitter_letterbox(image, boxes, labels, self.image_size)
        else:
            image, boxes = _letterbox(image, boxes, self.image_size)
        new_w, new_h = self.image_size

        # Photometric augmentations approximating real ultrasound variability
        # (probe gain/contrast settings, machine-to-machine brightness curves).
        if self.augment:
            if torch.rand(1).item() < 0.5:
                image = F.adjust_brightness(image, torch.empty(1).uniform_(0.8, 1.2).item())
            if torch.rand(1).item() < 0.5:
                image = F.adjust_contrast(image, torch.empty(1).uniform_(0.8, 1.2).item())
            if torch.rand(1).item() < 0.5:
                image = F.adjust_gamma(image, torch.empty(1).uniform_(0.7, 1.4).item())

        # torch.as_tensor([]) would give shape (0,) instead of (0,4); guard
        # against it explicitly since _scale_jitter_letterbox's cropping can
        # (rarely) drop every box in a sample.
        boxes = torch.zeros((0, 4), dtype=torch.float32) if len(boxes) == 0 else torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        # Convert image to tensor
        image_tensor = F.to_tensor(image)  # [3, H, W], float [0, 1]

        # Horizontal flip
        if self.augment and torch.rand(1).item() > 0.5:
            image_tensor = F.hflip(image_tensor)
            boxes_flipped = boxes.clone()
            boxes_flipped[:, 0] = new_w - boxes[:, 2]
            boxes_flipped[:, 2] = new_w - boxes[:, 0]
            boxes = boxes_flipped

        # Speckle-like Gaussian noise, characteristic of ultrasound imaging.
        if self.augment and torch.rand(1).item() < 0.3:
            noise_std = torch.empty(1).uniform_(0.01, 0.03).item()
            image_tensor = (image_tensor + torch.randn_like(image_tensor) * noise_std).clamp(0.0, 1.0)

        # Normalize using the pretrained MobileNetV3 backbone's expected stats
        image_tensor = F.normalize(image_tensor, mean=MOBILENET_MEAN, std=MOBILENET_STD)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
        }

        return image_tensor, target


def collate_fn(batch):
    """Custom collate for detection (variable number of boxes per image)."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def get_dataloader(
    annotation_file: str,
    batch_size: int = 8,
    shuffle: bool = True,
    augment: bool = False,
    image_size: Tuple[int, int] = (512, 512),
    num_workers: int = 4,
) -> DataLoader:
    """Create a DataLoader for the ultrasound detection dataset."""
    dataset = UltrasoundBBoxDataset(
        annotation_file=annotation_file,
        data_root=DATA_ROOT,
        image_size=image_size,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

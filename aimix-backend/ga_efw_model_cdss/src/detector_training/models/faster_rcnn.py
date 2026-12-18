"""
Faster R-CNN with MobileNetV3-Large backbone (lightweight).
Uses torchvision's built-in Faster R-CNN with a lightweight backbone.
"""
from typing import Optional

import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


class _BackboneWithNeck(nn.Module):
    """MobileNetV3 features + a 1x1 channel-reduction neck.

    Without this, the RPN and ROI box head see MobileNetV3's raw 960-channel
    output directly. Their parameter counts scale with in_channels^2 (RPN's
    3x3 conv) and in_channels*hidden_dim (box head's first FC layer
    respectively), so at 960 channels they end up LARGER than a standard
    ResNet50-FPN Faster R-CNN's equivalent heads (which see FPN's reduced
    256-channel output) - completely swamping the backbone's real ~9x
    parameter savings over ResNet50. This neck (same principle as an FPN's
    lateral convolutions, just for one feature map instead of a pyramid)
    restores that saving at the full-model level.
    """

    def __init__(self, body: nn.Module, in_channels: int, out_channels: int):
        super().__init__()
        self.body = body  # pretrained MobileNetV3 features, unchanged
        self.neck = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.out_channels = out_channels

    def forward(self, x):
        return self.neck(self.body(x))


def build_faster_rcnn(
    num_classes: int,
    pretrained_backbone: bool = True,
    freeze_backbone_until: int = 13,
    neck_out_channels: Optional[int] = None,
) -> FasterRCNN:
    """
    Build a lightweight Faster R-CNN using MobileNetV3-Large backbone.

    Args:
        num_classes: Number of classes (including background).
        pretrained_backbone: Whether to use pretrained backbone weights.
        freeze_backbone_until: Freeze the first N of the backbone's 17 feature
            blocks (only when pretrained_backbone=True). With ~370 training
            images, fine-tuning the full backbone risks overfitting. MobileNetV3's
            parameter count is heavily back-loaded (blocks 0-6 hold ~2% of the
            backbone's ~3M params, blocks 11-15 hold the rest), so the cutoff is
            set past the cheap low-level blocks and into the mid-capacity ones,
            leaving only the last few, highest-capacity blocks plus the freshly
            initialized RPN/ROI heads trainable. Set to 0 to fine-tune everything.
        neck_out_channels: If set, wraps the backbone with a 1x1 conv neck that
            reduces its output to this many channels before the RPN/ROI heads
            (see _BackboneWithNeck and build_reduced_faster_rcnn). Default None
            preserves the original, unwrapped backbone exactly - including its
            module names - so existing checkpoints stay loadable.

    Returns:
        FasterRCNN model.
    """
    # Load MobileNetV3-Large backbone
    if pretrained_backbone:
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        backbone_model = mobilenet_v3_large(weights=weights)
    else:
        backbone_model = mobilenet_v3_large(weights=None)

    # Use the features (convolutional layers) as backbone
    backbone_body = backbone_model.features

    if pretrained_backbone and freeze_backbone_until > 0:
        for block in backbone_body[:freeze_backbone_until]:
            for p in block.parameters():
                p.requires_grad = False

    if neck_out_channels is None:
        # MobileNetV3-Large outputs 960 channels
        backbone = backbone_body
        backbone.out_channels = 960
    else:
        backbone = _BackboneWithNeck(backbone_body, in_channels=960, out_channels=neck_out_channels)

    # Anchor sizes/ratios tuned from the actual train+val+test bbox distribution
    # (sqrt(box area) at 512x512, aspect-preserving letterbox): p5=91, p25=151,
    # p50=221, p75=290, p90=346, p95=371 px. femur boxes are markedly elongated
    # (median w/h aspect ratio ~3.3, vs ~0.9-1.1 for abdomen/head/chest), so a
    # wider aspect ratio is added to cover it.
    anchor_generator = AnchorGenerator(
        sizes=((64, 128, 224, 384),),
        aspect_ratios=((0.5, 1.0, 2.0, 3.5),),
    )

    # ROI pooling output size
    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=["0"],
        output_size=7,
        sampling_ratio=2,
    )

    # Inputs are already normalized with the MobileNetV3 pretrained stats in
    # the dataset (see dataset.MOBILENET_MEAN/STD), so disable FasterRCNN's
    # own internal normalization to avoid applying it twice.
    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        min_size=512,
        max_size=512,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
    )

    return model


def build_reduced_faster_rcnn(
    num_classes: int,
    pretrained_backbone: bool = True,
    freeze_backbone_until: int = 13,
    neck_out_channels: int = 256,
) -> FasterRCNN:
    """
    Same as build_faster_rcnn, but with a 1x1 channel-reduction neck (960 ->
    neck_out_channels) between the MobileNetV3 backbone and the RPN/ROI
    heads. See _BackboneWithNeck's docstring for why this matters: without
    it, the RPN and ROI box head's parameter counts scale with MobileNetV3's
    full 960-channel width, making them larger than a standard ResNet50-FPN
    Faster R-CNN's equivalent heads and erasing the backbone's real
    parameter savings at the full-model level. 256 matches FPN's standard
    channel width, for a direct, like-for-like comparison.
    """
    return build_faster_rcnn(
        num_classes,
        pretrained_backbone=pretrained_backbone,
        freeze_backbone_until=freeze_backbone_until,
        neck_out_channels=neck_out_channels,
    )

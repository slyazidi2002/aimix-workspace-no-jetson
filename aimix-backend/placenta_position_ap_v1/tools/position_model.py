"""Patient-level A/P classification with MobileNetV3-Small."""

import torch
from torch import nn
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)


def masked_mean(x, mask, dim):
    """Mean over valid elements only."""
    mask = mask.to(dtype=x.dtype)

    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)

    numerator = (x * mask).sum(dim=dim)
    denominator = mask.sum(dim=dim).clamp_min(1.0)

    return numerator / denominator


class PositionMobileNetV3(nn.Module):
    def __init__(
        self,
        pretrained=True,
        dropout=0.2,
        frame_chunk_size=16,
    ):
        super().__init__()

        if frame_chunk_size < 1:
            raise ValueError("frame_chunk_size must be >= 1")

        self.frame_chunk_size = frame_chunk_size

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained else None
        )

        backbone = mobilenet_v3_small(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool

        feature_dim = backbone.classifier[0].in_features
        self.feature_dim = feature_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 1),
        )

        self.register_buffer(
            "imagenet_mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "imagenet_std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

    def _extract_frame_features(self, images):
        """Extract features from valid grayscale frames."""

        # [N,1,H,W] -> [N,3,H,W]
        images = images.repeat(1, 3, 1, 1)

        images = (
            images - self.imagenet_mean
        ) / self.imagenet_std

        x = self.features(images)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        return x

    def forward(
        self,
        images,
        frame_mask,
        sweep_mask,
        return_features=False,
    ):
        """
        images:     [B,S,F,1,H,W]
        frame_mask: [B,S,F]
        sweep_mask: [B,S]

        returns:
            logits [B]
        """

        if images.ndim != 6:
            raise ValueError(
                f"Expected [B,S,F,C,H,W], got {images.shape}"
            )

        b, s, f, c, h, w = images.shape

        if c != 1:
            raise ValueError("Expected grayscale channel C=1")

        if frame_mask.shape != (b, s, f):
            raise ValueError("Invalid frame_mask shape")

        if sweep_mask.shape != (b, s):
            raise ValueError("Invalid sweep_mask shape")

        frame_mask = frame_mask.bool()
        sweep_mask = sweep_mask.bool()

        if not torch.equal(
            frame_mask.any(dim=2),
            sweep_mask,
        ):
            raise ValueError(
                "frame_mask and sweep_mask are inconsistent"
            )

        if not sweep_mask.any(dim=1).all():
            raise ValueError(
                "Every patient must have a valid sweep"
            )

        # Flatten all patient/sweep/frame dimensions.
        flat_images = images.reshape(
            b * s * f, c, h, w
        )

        flat_mask = frame_mask.reshape(-1)

        # Only valid frames are sent to MobileNet.
        valid_images = flat_images[flat_mask]

        feature_chunks = []

        for chunk in valid_images.split(
            self.frame_chunk_size
        ):
            feature_chunks.append(
                self._extract_frame_features(chunk)
            )

        valid_features = torch.cat(
            feature_chunks, dim=0
        )

        # Scatter features back into the padded structure.
        flat_features = valid_features.new_zeros(
            (b * s * f, self.feature_dim)
        )

        flat_features = flat_features.index_copy(
            0,
            flat_mask.nonzero(as_tuple=True)[0],
            valid_features,
        )

        frame_features = flat_features.reshape(
            b, s, f, self.feature_dim
        )

        # [B,S,F,D] -> [B,S,D]
        sweep_features = masked_mean(
            frame_features,
            frame_mask,
            dim=2,
        )

        # [B,S,D] -> [B,D]
        patient_features = masked_mean(
            sweep_features,
            sweep_mask,
            dim=1,
        )

        logits = self.classifier(
            patient_features
        ).squeeze(-1)

        if return_features:
            return {
                "logits": logits,
                "patient_features": patient_features,
                "sweep_features": sweep_features,
            }

        return logits

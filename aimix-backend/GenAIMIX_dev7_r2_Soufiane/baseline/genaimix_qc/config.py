"""Configuration contains research parameters, not clinical cutoffs."""
from dataclasses import dataclass, asdict, field
import math


@dataclass
class QCConfig:
    near_black_le: float = 5.0
    near_white_ge: float = 250.0
    endpoint_fraction: float = .98
    relative_z: float = 4.0
    brightness_scale_floor: float = 5.0
    window_seconds: float = 1.0
    timing_gap_factor: float = 3.0
    max_decoded_bytes: int = 2_000_000_000
    decoder_threads: int | None = None
    candidate_mask: bool = True
    reviewed_mask: dict | None = None
    protocol: dict | None = None
    recording_protocol_applies: bool | None = None  # Explicit opt-in for nurse 10-second rule
    matched_lag_seconds: float = .134
    matched_lag_tolerance_seconds: float = .010
    common_gradient_size: tuple[int, int] | None = None  # (width, height), optional reduction only
    # Optional absolute event rules have NO default thresholds.
    darkness_fraction_min: float | None = None
    darkness_min_seconds: float | None = None
    near_identical_mae_max: float | None = None
    freeze_min_seconds: float | None = None
    experimental_rule_source: str | None = None
    absolute_rule_region: str = 'full_frame'
    calibration_profiles: list = field(default_factory=list)

    appearance_review_enabled: bool = False
    appearance_allow_full_frame: bool = False
    appearance_allow_unreviewed_region: bool = False
    appearance_review_region: dict | None = None
    appearance_review_rules: dict = field(default_factory=dict)
    # Explicit darkness-only research option; historical opt-in behavior is default.
    appearance_darkness_method: str = 'hybrid_v1'
    appearance_brightness_method: str = 'hybrid_v1'

    def validate(self):
        if type(self.appearance_brightness_method) is not str or self.appearance_brightness_method not in ('hybrid_v1','intensity_hybrid_v1'):
            raise ValueError('Unknown appearance_brightness_method')
        if type(self.appearance_darkness_method) is not str or self.appearance_darkness_method not in ('hybrid_v1','intensity_persistence_v1'):
            raise ValueError('Unknown appearance_darkness_method')
        for value in (self.appearance_review_enabled, self.appearance_allow_full_frame, self.appearance_allow_unreviewed_region):
            if type(value) is not bool: raise ValueError('Appearance opt-ins must be explicit booleans')
        if self.appearance_review_region is not None and not isinstance(self.appearance_review_region, dict):
            raise ValueError('appearance_review_region must be an object or null')
        from .appearance import rules
        rules(self)

        if self.recording_protocol_applies is not None and type(self.recording_protocol_applies) is not bool:
            raise ValueError("recording_protocol_applies must be true, false or null")
        values = [self.near_black_le, self.near_white_ge, self.endpoint_fraction,
                  self.relative_z, self.brightness_scale_floor, self.window_seconds, self.timing_gap_factor]
        if not all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
            raise ValueError('Nonfinite or invalid research settings')
        if not 0 <= self.near_black_le < self.near_white_ge <= 255:
            raise ValueError('Expected decoded 8-bit intensity endpoints')
        if not 0 < self.endpoint_fraction <= 1 or min(self.relative_z, self.brightness_scale_floor, self.window_seconds) <= 0 or self.timing_gap_factor <= 1:
            raise ValueError('Invalid fraction, scale, window or timing gap setting')
        if self.max_decoded_bytes <= 0 or (self.decoder_threads is not None and self.decoder_threads < 1):
            raise ValueError('Invalid resource configuration')
        for v in (self.matched_lag_seconds, self.matched_lag_tolerance_seconds):
            if not isinstance(v, (float, int)) or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError('Invalid matched-lag settings')
        if not 0 <= self.matched_lag_tolerance_seconds < self.matched_lag_seconds:
            raise ValueError('Require positive requested lag and tolerance smaller than lag')
        if self.common_gradient_size is not None:
            if not isinstance(self.common_gradient_size, (list, tuple)) or len(self.common_gradient_size) != 2 or any(type(v) is not int or v < 2 for v in self.common_gradient_size):
                raise ValueError('common_gradient_size must be [width, height], integers >=2')
        if self.absolute_rule_region not in ('full_frame','reviewed_region','unapproved_region'):
            raise ValueError('Absolute event rules require an explicit supported measurement region')
        for first, second, is_fraction in [(self.darkness_fraction_min, self.darkness_min_seconds, True),
                                            (self.near_identical_mae_max, self.freeze_min_seconds, False)]:
            if (first is None) != (second is None):
                raise ValueError('Supply both event severity and minimum duration, or neither')
            if first is not None:
                if not self.experimental_rule_source:
                    raise ValueError('Optional rules require experimental_rule_source')
                if not math.isfinite(first) or not math.isfinite(second) or first < 0 or second < 0 or (is_fraction and first > 1):
                    raise ValueError('Invalid optional event rule')
        if self.protocol is not None:
            p = self.protocol
            if not p.get('id') or not p.get('source') or not isinstance(p.get('minimum_duration_s'), (int,float)) or not math.isfinite(p['minimum_duration_s']) or p['minimum_duration_s'] <= 0:
                raise ValueError('Protocol requires id, source and positive minimum_duration_s')
        return self

    def to_dict(self):
        return asdict(self)

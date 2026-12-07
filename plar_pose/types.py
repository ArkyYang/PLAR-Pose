from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class PLARPoseResult:
    image_id: str = ''
    decision_status: str = 'REJECT'
    reason: str = ''
    pose_valid: bool = False
    translation_mm: Optional[list] = None
    rotation_matrix: Optional[list] = None
    rotation_vector: Optional[list] = None
    reference_center_mm: Optional[list] = None
    approach_normal: Optional[list] = None
    inplane_direction: Optional[list] = None
    tool_alignment_point_mm: Optional[list] = None
    selected_template: Optional[str] = None
    num_hypotheses: int = 0
    point_reprojection_error: Optional[float] = None
    contour_error: Optional[float] = None
    line_error: Optional[float] = None
    pose_uncertainty: Optional[dict] = None
    alignment_risk_score: Optional[float] = None
    pose_confidence: Optional[float] = None
    ambiguity_flag: bool = False
    calibrated: bool = False
    coordinate_transform: str = 'F_shell -> F_camera'
    output_coordinate_frame: str = 'F_camera'
    units: dict = field(default_factory=lambda: {
        'translation': 'mm', 'rotation_vector': 'radians', 'rotation_matrix': 'unitless',
        'direction_vectors': 'unitless', 'angular_errors_and_uncertainty': 'degrees',
        'point_contour_line_errors': 'pixels', 'center_raw_px': 'raw_JPEG_pixels'})
    center_raw_px: Optional[list] = None
    hypotheses: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    latency_seconds: float = 0.0

    def to_dict(self):
        return asdict(self)


class CalibrationError(ValueError):
    pass

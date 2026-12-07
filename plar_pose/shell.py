from pathlib import Path
import numpy as np
import yaml
import cv2
from .geometry import array, point_degeneracy
from .types import CalibrationError


class Shell:
    def __init__(self, data, allow_provisional=False):
        self.data = data
        if data.get('frame') != 'F_shell' or data.get('units') != 'mm':
            raise CalibrationError('Shell must use F_shell and millimeters')
        self.provisional = data.get('physical_scale_verified') is not True
        if self.provisional and not allow_provisional:
            raise CalibrationError('independently_validated_physical_geometry_missing')
        dimensions = data.get('measured_dimensions_mm') or {}
        self.outer = array(data.get('outer_contour_mm', []))
        if self.outer.ndim != 2 or self.outer.shape[1:] != (3,) or len(self.outer) < 4:
            raise CalibrationError('physical_outer_contour_missing')
        if not np.allclose(self.outer[:, 2], 0) or point_degeneracy(self.outer) < 1e-5:
            raise CalibrationError('physical_reference_plane_invalid')
        if not self.provisional and not all(isinstance(dimensions.get(k), (float, int)) and dimensions[k] > 0 for k in ('width', 'height')):
            raise CalibrationError('measured_reference_dimensions_missing')
        if data.get('regions_verified') is not True or not data.get('valid_plane_regions_mm'):
            raise CalibrationError('verified_planar_feature_regions_missing')
        self.valid = [array(p)[:, :2] for p in data['valid_plane_regions_mm']]
        self.excluded = [array(p)[:, :2] for p in data.get('excluded_plane_regions_mm', [])]
        for p in self.valid + self.excluded:
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or abs(cv2.contourArea(p.astype(np.float32))) <= 0:
                raise CalibrationError('Invalid physical plane region polygon')
        self.contour_verified = data.get('outer_contour_verified') is True
        explicit = data.get('line_segments_mm')
        self.segments = array(explicit) if explicit else np.stack([self.outer, np.roll(self.outer, -1, axis=0)], axis=1)
        if self.segments.ndim != 3 or self.segments.shape[1:] != (2, 3):
            raise CalibrationError('Invalid physical line segments')
        offset = data.get('tool_offset_shell_mm')
        self.tool_offset = None if offset is None else array(offset, (3,))
        self.area = abs(float(cv2.contourArea(self.outer[:, :2].astype(np.float32))))

    @classmethod
    def load(cls, path, allow_provisional=False):
        if path is None or not Path(path).is_file():
            raise CalibrationError('shell_geometry_file_missing')
        return cls(yaml.safe_load(Path(path).read_text()), allow_provisional)

    def contains(self, xyz):
        output = []
        for point in np.asarray(xyz):
            xy = tuple(map(float, point[:2]))
            outer = cv2.pointPolygonTest(self.outer[:, :2].astype(np.float32), xy, False) >= 0
            inside = any(cv2.pointPolygonTest(p.astype(np.float32), xy, False) >= 0 for p in self.valid)
            excluded = any(cv2.pointPolygonTest(p.astype(np.float32), xy, False) >= 0 for p in self.excluded)
            output.append(outer and inside and not excluded)
        return np.array(output, bool)

    def samples(self, spacing_mm):
        if spacing_mm <= 0:
            raise ValueError('Contour spacing must be positive')
        pts, ids = [], []
        for i, (a, b) in enumerate(self.segments):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing_mm)))
            pts.extend(np.linspace(a, b, n))
            ids.extend([i] * n)
        return np.asarray(pts), np.asarray(ids)

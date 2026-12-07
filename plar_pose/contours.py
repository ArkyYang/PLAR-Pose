"""Candidate-gated boundary evidence; internal/background edges are not global targets."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.ndimage import map_coordinates


@dataclass
class ContourEvidence:
    distance_map: np.ndarray
    model_points: np.ndarray
    line_constraints: list = field(default_factory=list)
    quality: float = 0.0
    reliable: bool = False
    supported_segments: int = 0
    contour_points: list = field(default_factory=list)
    contour_lines: list = field(default_factory=list)


def sample_map(image, xy, outside=None):
    if outside is None:
        outside = float(max(image.shape))
    return map_coordinates(image, [xy[:, 1], xy[:, 0]], order=1, mode='constant', cval=outside, prefilter=False)


def extract_edges(gray, cfg):
    blur = cv2.GaussianBlur(gray, (0, 0), cfg['gaussian_sigma'])
    edges = cv2.Canny(blur, *cfg['canny'])
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(blur)[0]
    return dict(edges=edges, gradient=np.dstack([gx, gy]),
                lines=np.empty((0, 4)) if lines is None else lines.reshape(-1, 4))


def segment_distances(points, a, b):
    delta = b - a
    fraction = np.clip((points - a) @ delta / max(float(delta @ delta), 1e-9), 0, 1)
    return np.linalg.norm(points - (a + fraction[:, None] * delta), axis=1)


def build_evidence(raw, shell, camera, candidate, cfg):
    points, ids = shell.samples(cfg['sample_spacing_mm'])
    uv = camera.project(points, candidate['rv'], candidate['t'])
    seg = camera.project(shell.segments.reshape(-1, 3), candidate['rv'], candidate['t']).reshape(-1, 2, 2)
    edges = raw['edges']
    yy, xx = np.nonzero(edges)
    coordinates = np.column_stack([xx, yy]).astype(float)
    keep = np.zeros(len(xx), bool)
    for a, b in seg:
        normal = np.array([-(b-a)[1], (b-a)[0]])
        normal /= max(np.linalg.norm(normal), 1e-9)
        grad = raw['gradient'][yy, xx]
        aligned = np.abs(grad @ normal) / np.maximum(np.linalg.norm(grad, axis=1), 1e-9)
        keep |= ((segment_distances(coordinates, a, b) <= cfg['corridor_px']) &
                 (aligned >= np.cos(np.radians(cfg['gradient_angle_deg']))))
    gated = np.zeros_like(edges)
    gated[yy[keep], xx[keep]] = 255
    if not keep.any():
        return ContourEvidence(np.full(edges.shape, float(max(edges.shape)), np.float32), points)
    distance = cv2.distanceTransform(255 - gated, cv2.DIST_L2, 5)
    d = sample_map(distance, uv)
    visible = d <= cfg['support_distance_px']
    quality = float(visible.mean())
    supported = len(np.unique(ids[visible]))
    reliable = quality >= cfg['min_support_fraction'] and supported >= cfg['min_supported_segments'] and shell.contour_verified
    constraints, observed_lines = [], []
    if cfg['line_enabled'] and reliable:
        for index, (a, b) in enumerate(seg):
            direction = b - a
            length = np.linalg.norm(direction)
            if length < 1e-9:
                continue
            direction /= length
            candidates = []
            for line in raw['lines']:
                c, e = line.reshape(2, 2)
                v = e - c
                norm = np.linalg.norm(v)
                if norm < cfg['min_line_length_px']:
                    continue
                align = abs(float(v @ direction) / norm)
                dist = segment_distances(np.array([(c+e)/2]), a, b)[0]
                if align >= np.cos(np.radians(cfg['line_angle_deg'])) and dist <= cfg['line_distance_px']:
                    candidates.append((dist, line))
            if candidates:
                _, line = min(candidates, key=lambda x: x[0])
                a2, b2 = line.reshape(2, 2)
                n = np.array([-(b2-a2)[1], (b2-a2)[0]])
                n /= np.linalg.norm(n)
                constraints.append(dict(points_mm=np.linspace(*shell.segments[index], 5), normal=n, offset=-float(n@a2)))
                observed_lines.append(line.tolist())
    # Observability/visibility frozen from initialization, not optimized to hide errors.
    selected = points[visible] if reliable else np.empty((0, 3))
    return ContourEvidence(distance, selected, constraints, quality, reliable, supported,
                           coordinates[keep].tolist(), observed_lines)

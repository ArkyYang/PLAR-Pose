"""Camera geometry: pixels remain pixels; only calibrated object points are mm."""
from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .types import CalibrationError


def array(value, shape=None):
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise CalibrationError('Non-numeric calibration') from e
    if not np.isfinite(a).all() or (shape and a.shape != shape):
        raise CalibrationError('Invalid calibration shape or non-finite values')
    return a


@dataclass
class Camera:
    K: np.ndarray
    D: np.ndarray
    width: int
    height: int

    def __post_init__(self):
        self.K = array(self.K, (3, 3))
        self.D = array(self.D).ravel()
        if (len(self.D) not in (4, 5, 8, 12, 14) or self.K[0, 0] <= 0 or self.K[1, 1] <= 0
                or not np.allclose(self.K[2], [0, 0, 1]) or self.width <= 0 or self.height <= 0):
            raise CalibrationError('Missing or invalid K/D/image dimensions')

    @classmethod
    def load(cls, path):
        if path is None or not Path(path).is_file():
            raise CalibrationError('camera_calibration_missing')
        data = yaml.safe_load(Path(path).read_text())
        try:
            return cls(data['camera_matrix'], data['dist_coeffs'], data['image_width'], data['image_height'])
        except (KeyError, TypeError) as e:
            raise CalibrationError('camera_K_D_or_dimensions_missing') from e

    def cropped(self, origin, width, height):
        x, y = origin
        if min(x, y) < 0 or x + width > self.width or y + height > self.height:
            raise CalibrationError('ROI outside calibrated raw image')
        K = self.K.copy()
        K[:2, 2] -= [x, y]
        return Camera(K, self.D.copy(), width, height)

    def normalized(self, xy):
        xy = np.ascontiguousarray(xy, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPointsIter(xy, self.K, self.D, None, None,
                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-12)).reshape(-1, 2)

    def rectified_pixels(self, xy):
        n = self.normalized(xy)
        return n * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]

    def project(self, points, rv, tv):
        return cv2.projectPoints(np.ascontiguousarray(points, dtype=np.float64),
               array(rv).reshape(3), array(tv).reshape(3), self.K, self.D)[0].reshape(-1, 2)


def check_rotation(R):
    R = array(R, (3, 3))
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1, atol=1e-6):
        raise CalibrationError('Rotation is not SO(3)')
    return R


def rigid_transform(R_camera_board, t_camera_board, T_board_shell):
    """T_board_shell maps shell coordinates into board coordinates."""
    T = array(T_board_shell, (4, 4))
    if not np.allclose(T[3], [0, 0, 0, 1]):
        raise CalibrationError('Invalid rigid transformation last row')
    Rb = check_rotation(T[:3, :3])
    Rc = check_rotation(R_camera_board)
    return Rc @ Rb, Rc @ T[:3, 3] + array(t_camera_board).reshape(3)


def map_to_plane(camera, image_points, normalized_to_shell_H):
    H = array(normalized_to_shell_H, (3, 3))
    if abs(np.linalg.det(H)) < 1e-12:
        raise CalibrationError('Singular normalized-image to physical-plane mapping')
    q = np.column_stack([camera.normalized(image_points), np.ones(len(image_points))]) @ H.T
    if np.any(np.abs(q[:, 2]) < 1e-10):
        raise CalibrationError('Plane mapping intersects a horizon')
    return np.column_stack([q[:, :2] / q[:, 2, None], np.zeros(len(q))])


def pose_to_plane_mapping(R, t):
    R = check_rotation(R)
    try:
        return np.linalg.inv(np.column_stack([R[:, 0], R[:, 1], array(t).reshape(3)]))
    except np.linalg.LinAlgError as e:
        raise CalibrationError('Reference camera lies on the plane') from e


def point_degeneracy(points):
    xy = np.asarray(points, float)[:, :2]
    if len(np.unique(xy, axis=0)) < 4:
        return 0.0
    eig = np.linalg.eigvalsh(np.cov(xy.T))
    return float(max(eig[0], 0) / max(eig[-1], 1e-12))


def pose_differences(a, b):
    Ra, Rb = np.asarray(a['R']), np.asarray(b['R'])
    angle = lambda x, y: float(np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1))))
    return dict(center_mm=float(np.linalg.norm(np.asarray(a['t']) - b['t'])),
                rotation_deg=float(np.degrees(Rotation.from_matrix(Ra.T @ Rb).magnitude())),
                normal_deg=angle(Ra[:, 2], Rb[:, 2]), direction_deg=angle(Ra[:, 0], Rb[:, 0]))


def initialize_ippe(points_mm, pixels, camera, template_id='', model='homography'):
    """Keep both positive-depth IPPE branches; do not collapse by reprojection rank."""
    obj = np.ascontiguousarray(points_mm, dtype=np.float64)
    xy = np.ascontiguousarray(camera.normalized(pixels)).reshape(-1, 1, 2)
    if obj.ndim != 2 or obj.shape[1] != 3 or len(obj) < 4 or len(xy) != len(obj):
        return []
    if not np.allclose(obj[:, 2], 0, atol=1e-8) or point_degeneracy(obj) <= 1e-8:
        return []
    solved = cv2.solvePnPGeneric(obj, xy, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for branch, (rv, tv) in enumerate(zip(solved[1], solved[2])):
        R, t = cv2.Rodrigues(rv)[0], tv.ravel()
        if not np.isfinite(t).all() or np.min((obj @ R.T + t)[:, 2]) <= 0:
            continue
        err = camera.project(obj, rv, tv) - pixels
        candidates.append(dict(template_id=template_id, filter_model=model, ippe_branch=branch,
            rv=rv.ravel().tolist(), R=R.tolist(), t=t.tolist(),
            point_error=float(np.sqrt(np.mean(np.sum(err * err, axis=1))))))
    return candidates

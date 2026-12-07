"""Only certified template planar features are associated with metric coordinates."""
from pathlib import Path
import cv2
import numpy as np
import yaml
from .config import sha
from .geometry import Camera, array, map_to_plane, point_degeneracy
from .types import CalibrationError


def sift(gray, cfg, mask=None):
    keys = ('nfeatures', 'nOctaveLayers', 'contrastThreshold', 'edgeThreshold', 'sigma')
    if cfg['equalize_hist']:
        gray = cv2.equalizeHist(gray)
    return cv2.SIFT_create(**{k: cfg[k] for k in keys}).detectAndCompute(gray, mask)


def physical_polygon_pixels(poly, camera, H):
    # Densify straight physical edges before distorting their image projections.
    xy = np.asarray(poly)[:, :2]
    p = np.vstack([np.linspace(a, b, 16) for a, b in zip(xy, np.roll(xy, -1, axis=0))])
    q = np.column_stack([p, np.ones(len(p))]) @ np.linalg.inv(H).T
    if np.any(np.abs(q[:, 2]) < 1e-9):
        raise CalibrationError('Template polygon crosses a projection horizon')
    normalized = np.column_stack([q[:, :2] / q[:, 2, None], np.ones(len(q))])
    return camera.project(normalized, np.zeros(3), np.zeros(3))


def planar_mask(shape, shell, camera, H):
    mask = np.zeros(shape, np.uint8)
    for region in shell.valid:
        cv2.fillPoly(mask, [np.rint(physical_polygon_pixels(region, camera, H)).astype(np.int32)], 255)
    outer = np.zeros_like(mask)
    cv2.fillPoly(outer, [np.rint(physical_polygon_pixels(shell.outer, camera, H)).astype(np.int32)], 255)
    mask &= outer
    for region in shell.excluded:
        cv2.fillPoly(mask, [np.rint(physical_polygon_pixels(region, camera, H)).astype(np.int32)], 0)
    # Border is always invalid, including descriptor support that would leave the crop.
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    return mask


def restrict_template_mask(mask, entry):
    """Intersect optional view-specific annotations with the frozen physical support."""
    if 'valid_polygons_crop_px' not in entry and 'excluded_polygons_crop_px' not in entry:
        return mask
    if not entry.get('valid_polygons_crop_px'):
        raise CalibrationError('View-specific template support requires valid polygons')
    visible = np.zeros_like(mask)
    for field, value in [('valid_polygons_crop_px',255),('excluded_polygons_crop_px',0)]:
        for polygon in entry.get(field,[]):
            p = array(polygon)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or abs(cv2.contourArea(p.astype(np.float32))) < 1:
                raise CalibrationError('Invalid view-specific plane polygon')
            cv2.fillPoly(visible,[np.rint(p).astype(np.int32)],value)
    return cv2.bitwise_and(mask,visible)


class TemplateBank:
    def __init__(self, manifest, shell, cfg):
        if manifest is None or not Path(manifest).is_file():
            raise CalibrationError('template_bank_missing')
        self.manifest = Path(manifest).resolve()
        data = yaml.safe_load(self.manifest.read_text())
        if data.get('frame') != 'F_shell' or not data.get('templates'):
            raise CalibrationError('Metric template bank in F_shell required')
        self.templates = []
        for entry in data['templates']:
            if entry.get('isolation_verified') is not True or entry.get('plane_regions_verified') is not True:
                raise CalibrationError('Template marker isolation and planar regions must be verified')
            if entry.get('mapping_verified') is not True and not cfg['allow_provisional_geometry']:
                raise CalibrationError('Template physical plane mapping not verified')
            path = Path(entry['image_path'])
            if not path.is_absolute():
                path = self.manifest.parent / path
            if not path.is_file() or sha(path) != entry.get('image_sha256'):
                raise CalibrationError('Template image missing or SHA256 mismatch')
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            camera = Camera(**entry['camera'])
            if image is None or image.shape != (camera.height, camera.width):
                raise CalibrationError('Template image/camera coordinates disagree')
            H = array(entry['image_to_shell_plane_H'], (3, 3))
            if entry.get('mapping_input_space') != 'undistorted_normalized_camera':
                raise CalibrationError('Canonical pixel coordinates are not physical mm coordinates')
            mask = restrict_template_mask(planar_mask(image.shape, shell, camera, H), entry)
            kp, des = sift(image, cfg['features'], mask)
            if des is None:
                raise CalibrationError('No usable planar SIFT features in template')
            distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            support = cfg['features']['descriptor_support_radius_factor']
            keep = [i for i, k in enumerate(kp) if distance[int(round(k.pt[1])), int(round(k.pt[0]))] > support * k.size]
            xyz = map_to_plane(camera, [kp[i].pt for i in keep], H) if keep else np.empty((0, 3))
            valid = shell.contains(xyz) if len(xyz) else []
            keep = [i for i, ok in zip(keep, valid) if ok]
            xyz = xyz[np.asarray(valid, bool)] if len(xyz) else xyz
            if len(keep) < cfg['matching']['min_matches']:
                raise CalibrationError('Too few planar descriptors after support-region exclusion')
            self.templates.append(dict(id=entry['id'], canonical=bool(entry.get('canonical')), path=str(path),
                kp=[kp[i] for i in keep], des=np.ascontiguousarray(des[keep]), xyz=xyz,
                mask=mask, planar_keypoints=[dict(pixel=list(kp[i].pt), point_mm=p.tolist()) for i, p in zip(keep, xyz)],
                mapping_H=H.tolist(), metric_status=entry.get('metric_status', 'unverified')))
        if len({t['id'] for t in self.templates}) != len(self.templates) or sum(t['canonical'] for t in self.templates) != 1:
            raise CalibrationError('Template IDs unique and exactly one canonical reference required')


def match(template, query_kp, query_des, cfg):
    if query_des is None or len(query_des) < 2:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    forward = bf.knnMatch(template['des'], query_des, k=2)
    reverse = bf.knnMatch(query_des, template['des'], k=2) if cfg['mutual'] else []
    rev = {p[0].queryIdx: p[0].trainIdx for p in reverse if len(p) == 2 and p[0].distance < cfg['ratio'] * p[1].distance}
    pairs, quality = [], []
    for p in forward:
        if len(p) != 2:
            continue
        a, b = p
        if a.distance >= cfg['ratio'] * b.distance or (cfg['mutual'] and rev.get(a.trainIdx) != a.queryIdx):
            continue
        pairs.append(a)
        ratio = a.distance / max(b.distance, 1e-12)
        quality.append((max(0., 1 - ratio / cfg['ratio']) + np.exp(-a.distance / cfg['distance_scale'])) / 2)
    if len(pairs) < cfg['min_matches']:
        return None
    return dict(xyz=np.array([template['xyz'][m.queryIdx] for m in pairs]),
                xy=np.array([query_kp[m.trainIdx].pt for m in pairs]), quality=np.array(quality),
                template_id=template['id'], total_matches=len(pairs))


def geometric_filter(corr, camera, shell, cfg, model, seed=42):
    xyz, xy = corr['xyz'], corr['xy']
    cv2.setRNGSeed(seed)
    source = np.ascontiguousarray(xyz[:, :2])
    target = np.ascontiguousarray(camera.rectified_pixels(xy))
    if model == 'homography':
        H, mask = cv2.findHomography(source, target, cv2.RANSAC, cfg['ransac_threshold_px'],
                                    maxIters=cfg['max_iters'], confidence=cfg['confidence'])
    elif model == 'affine':
        A, mask = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
             ransacReprojThreshold=cfg['ransac_threshold_px'], maxIters=cfg['max_iters'], confidence=cfg['confidence'])
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    else:
        raise ValueError('Unknown geometric filter ' + model)
    if H is None or mask is None:
        return None
    good = mask.ravel().astype(bool)
    n = int(good.sum())
    if n < cfg['min_inliers'] or n / len(good) < cfg['min_inlier_ratio']:
        return None
    pts = xyz[good]
    eigen = point_degeneracy(pts)
    coverage = float(np.clip(cv2.contourArea(cv2.convexHull(pts[:, :2].astype(np.float32))) / shell.area, 0, 1))
    lo, hi = shell.outer[:, :2].min(0), shell.outer[:, :2].max(0)
    cells = np.clip(((pts[:, :2] - lo) / (hi - lo) * cfg['grid']).astype(int), 0, np.array(cfg['grid']) - 1)
    occupied = len(np.unique(cells, axis=0))
    if eigen < cfg['min_eigen_ratio'] or coverage < cfg['min_coverage'] or occupied < cfg['min_occupied_grids']:
        return None
    return dict(xyz=pts, xy=xy[good], quality=corr['quality'][good], total_matches=len(good),
                inlier_ratio=n / len(good), num_inliers=n, coverage=coverage, occupied_grids=occupied,
                degeneracy=eigen, filter_model=model, template_id=corr['template_id'],
                image_filter_H=H.tolist(), inlier_indices=np.flatnonzero(good).tolist())

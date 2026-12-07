import copy
import cv2
import numpy as np
from scipy.optimize import least_squares
from .contours import sample_map


def objective(parameters, corr, camera, shell, evidence, cfg, init_cfg):
    opt = cfg['optimization']
    rv, t = parameters[:3], parameters[3:]
    pred = camera.project(corr['xyz'], rv, t)
    weights = np.maximum(corr['quality'], 1e-6)
    weights /= weights.mean()
    block = [((pred - corr['xy']) * np.sqrt(weights[:, None]) / opt['point_sigma_px'] *
              np.sqrt(opt['point_weight'] / max(len(pred), 1))).ravel()]
    if evidence is not None and evidence.reliable and opt['contour_weight'] > 0 and len(evidence.model_points):
        projected = camera.project(evidence.model_points, rv, t)
        block.append(sample_map(evidence.distance_map, projected) / opt['contour_sigma_px'] *
                     np.sqrt(opt['contour_weight'] / len(projected)))
    if evidence is not None and evidence.reliable and opt['line_weight'] > 0 and evidence.line_constraints:
        line = []
        for c in evidence.line_constraints:
            line.extend(camera.project(c['points_mm'], rv, t) @ c['normal'] + c['offset'])
        block.append(np.array(line) / opt['line_sigma_px'] * np.sqrt(opt['line_weight'] / len(line)))
    if opt['geometry_weight'] > 0:
        R = cv2.Rodrigues(rv)[0]
        depth = (shell.outer @ R.T + t)[:, 2]
        facing = float(R[:, 2] @ (-t / max(np.linalg.norm(t), 1e-12)))
        # Plane rigidity and Z=0 are exact model constraints. Barriers prevent nonphysical camera solutions.
        barrier = [max(0., init_cfg['min_depth_mm'] - depth.min()) / opt['geometry_depth_sigma_mm'],
                   max(0., depth.max() - init_cfg['max_depth_mm']) / opt['geometry_depth_sigma_mm'],
                   max(0., np.cos(np.radians(init_cfg['max_view_angle_deg'])) - facing) / opt['geometry_normal_sigma']]
        block.append(np.sqrt(opt['geometry_weight']) * np.array(barrier))
    return np.concatenate(block)


def diagnostics(parameters, corr, camera, shell, evidence, cfg):
    rv, t = parameters[:3], parameters[3:]
    R = cv2.Rodrigues(rv)[0]
    errors = np.linalg.norm(camera.project(corr['xyz'], rv, t) - corr['xy'], axis=1)
    contour, line = None, None
    if evidence is not None and evidence.reliable:
        if len(evidence.model_points):
            contour = float(sample_map(evidence.distance_map, camera.project(evidence.model_points, rv, t)).mean())
        line_errors = []
        for c in evidence.line_constraints:
            line_errors.extend(abs(camera.project(c['points_mm'], rv, t) @ c['normal'] + c['offset']))
        line = float(np.mean(line_errors)) if line_errors else None
    depth = (shell.outer @ R.T + t)[:, 2]
    facing = float(R[:, 2] @ (-t / max(np.linalg.norm(t), 1e-12)))
    valid = (depth.min() >= cfg['initialization']['min_depth_mm'] and depth.max() <= cfg['initialization']['max_depth_mm']
             and facing >= np.cos(np.radians(cfg['initialization']['max_view_angle_deg']))
             and np.sqrt(np.mean(errors**2)) <= cfg['optimization']['max_point_rms_px'])
    return dict(rv=rv.tolist(), R=R.tolist(), t=t.tolist(), point_error=float(np.sqrt(np.mean(errors**2))),
                contour_error=contour, line_error=line, min_depth_mm=float(depth.min()),
                normal=R[:, 2].tolist(), direction=R[:, 0].tolist(), physical_valid=bool(valid))


def refine(candidate, corr, camera, shell, evidence, cfg):
    start = np.r_[candidate['rv'], candidate['t']]
    before = diagnostics(start, corr, camera, shell, evidence, cfg)
    end, solution = start, None
    if cfg['optimization']['enabled']:
        solution = least_squares(objective, start, args=(corr, camera, shell, evidence, cfg, cfg['initialization']),
            jac=cfg['optimization']['finite_difference'], loss=cfg['optimization']['loss'],
            f_scale=cfg['optimization']['f_scale'], max_nfev=cfg['optimization']['max_nfev'], x_scale='jac')
        if np.isfinite(solution.x).all():
            end = solution.x
    after = diagnostics(end, corr, camera, shell, evidence, cfg)
    result = copy.deepcopy(candidate)
    result.update(after, before=before, refinement=dict(enabled=cfg['optimization']['enabled'],
         converged=None if solution is None else bool(solution.success), nfev=0 if solution is None else solution.nfev,
         residuals_before=objective(start, corr, camera, shell, evidence, cfg, cfg['initialization']).tolist(),
         residuals_after=objective(end, corr, camera, shell, evidence, cfg, cfg['initialization']).tolist(),
         contour_enabled=bool(evidence is not None and evidence.reliable),
         contour_quality=0.0 if evidence is None else evidence.quality))
    result.update(num_inliers=corr['num_inliers'], inlier_ratio=corr['inlier_ratio'], spatial_coverage=corr['coverage'],
                  degeneracy=corr['degeneracy'], occupied_grids=corr['occupied_grids'])
    return result

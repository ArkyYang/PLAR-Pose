"""Online estimator: crop pixels + camera + frozen plane bank. No Tag/GT imports."""
import copy
import time
from pathlib import Path
import cv2
import numpy as np
from .config import load_config, resolve, sha, fingerprint
from .geometry import Camera, initialize_ippe
from .shell import Shell
from .features import TemplateBank, sift, match, geometric_filter
from .contours import extract_edges, build_evidence
from .optimize import refine
from .reliability import RiskModel, estimate_uncertainty, choose, score_shared_evidence
from .types import PLARPoseResult, CalibrationError


def binding(cfg, camera_path, shell_path, bank_path):
    c = copy.deepcopy(cfg)
    c['reliability']['calibration_artifact'] = None
    c['reliability'].pop('rejection', None)  # B4 vs Full changes only the decision, not the predictor.
    c.pop('variant', None)
    c.pop('variants', None)
    return dict(config_sha256=fingerprint(c), camera_sha256=sha(camera_path), shell_sha256=sha(shell_path),
                template_manifest_sha256=sha(bank_path),
                code_sha256={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                opencv_version=cv2.__version__, numpy_version=np.__version__)


class PLARPoseEstimator:
    def __init__(self, cfg=None):
        self.cfg = copy.deepcopy(cfg or load_config())
        self.camera = self.shell = self.bank = None
        self.risk_model = RiskModel(None, None)
        self.errors = []
        self.binding = None
        try:
            cp, sp, bp = [resolve(self.cfg[k]) for k in ('camera', 'shell_geometry', 'template_bank')]
            self.camera = Camera.load(cp)
            self.shell = Shell.load(sp, self.cfg['allow_provisional_geometry'])
            self.bank = TemplateBank(bp, self.shell, self.cfg)
            self.binding = binding(self.cfg, cp, sp, bp)
            use_risk = self.cfg['reliability']['rejection'] or self.cfg['reliability']['ranking'] == 'alignment_risk'
            self.risk_model = RiskModel(resolve(self.cfg['reliability']['calibration_artifact']) if use_risk else None, self.binding)
        except (CalibrationError, OSError, KeyError, TypeError, ValueError) as e:
            self.errors.append(str(e))

    def estimate(self, roi, image_id='', origin_raw=(0, 0), isolation_verified=False):
        start = time.perf_counter()
        result = PLARPoseResult(image_id=image_id)
        def finish():
            result.latency_seconds = time.perf_counter()-start
            return result
        # Marker identity, corners, reference GT and pose are never accepted as online inputs.
        if self.cfg['require_roi_isolation_certificate'] and isolation_verified is not True:
            result.reason = 'roi_marker_isolation_unverified'
            return finish()
        if self.errors:
            result.decision_status = 'INSUFFICIENT_CALIBRATION'
            result.reason = '; '.join(self.errors)
            return finish()
        if roi is None or roi.ndim not in (2, 3) or min(roi.shape[:2]) < 8:
            result.reason = 'invalid_or_empty_measurement_ROI'
            return finish()
        try:
            camera = self.camera.cropped(origin_raw, roi.shape[1], roi.shape[0])
        except CalibrationError as e:
            result.decision_status = 'INSUFFICIENT_CALIBRATION'
            result.reason = str(e)
            return finish()
        cfg = self.cfg
        cv2.setRNGSeed(cfg['seed'])
        gray = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kp, des = sift(gray, cfg['features'])
        result.diagnostics.update(query_keypoints=len(kp), origin_raw=list(origin_raw), camera_K_crop=camera.K.tolist(),
            source_frame='unrotated_raw_JPEG_crop', metric_status=self.shell.data['metric_status'],
            metric_calibration_provisional=self.shell.provisional,
            calibration_binding=self.binding, risk_calibrated=self.risk_model.data is not None)
        if des is None:
            result.reason = 'insufficient_ROI_texture_features'
            return finish()
        raw_edges = extract_edges(gray, cfg['contours']) if cfg['contours']['enabled'] else None
        templates = self.bank.templates if cfg['initialization']['multi_template'] else [t for t in self.bank.templates if t['canonical']]
        logs, pending = [], []
        for template in templates[:cfg['initialization']['max_templates']]:
            corr = match(template, kp, des, cfg['matching'])
            if corr is None:
                logs.append(dict(template_id=template['id'], reason='insufficient_mutual_ratio_matches'))
                continue
            for model in cfg['matching']['filter_models']:
                try:
                    c = geometric_filter(corr, camera, self.shell, cfg['matching'], model, cfg['seed'])
                except (cv2.error, ValueError, np.linalg.LinAlgError) as e:
                    logs.append(dict(template_id=template['id'], filter_model=model, reason='geometric_filter_failed: '+str(e)))
                    continue
                if c is None:
                    logs.append(dict(template_id=template['id'], filter_model=model, reason='RANSAC_or_spatial_coverage_failed'))
                    continue
                initial = initialize_ippe(c['xyz'], c['xy'], camera, template['id'], model)
                if not cfg['initialization']['multi_hypothesis']:
                    initial = sorted(initial, key=lambda h: h['point_error'])[:1]
                for h in initial:
                    pending.append((h, c))
        result.diagnostics['matching'] = logs
        # Budget is explicit. Never silently truncate raw IPPE branches beyond this bound.
        if len(pending) > cfg['initialization']['max_hypotheses']:
            result.reason = 'hypothesis_budget_exceeded_no_mode_silently_discarded'
            return finish()
        fitted = []
        rng = np.random.default_rng(cfg['seed'])
        for h, c in pending:
            ev = build_evidence(raw_edges, self.shell, camera, h, cfg['contours']) if raw_edges is not None else None
            try:
                refined = refine(h, c, camera, self.shell, ev, cfg)
                refined['correspondences_2d3d'] = dict(points_mm=c['xyz'].tolist(), observations_crop_px=c['xy'].tolist(),
                    match_quality=c['quality'].tolist(), inlier_ratio=c['inlier_ratio'], spatial_coverage=c['coverage'])
                refined['planar_keypoints'] = len(next(t for t in templates if t['id'] == h['template_id'])['xyz'])
                refined['contour_quality'] = 0.0 if ev is None else ev.quality
                refined['contour_fallback_to_points'] = ev is None or not ev.reliable
                refined['contour_lines'] = [] if ev is None else ev.contour_lines
                # Store a bounded diagnostic count, no edge pixel/GT lookup during ranking.
                refined['contour_points_count'] = 0 if ev is None else len(ev.contour_points)
                fitted.append((refined, c, ev))
            except (ValueError, cv2.error, np.linalg.LinAlgError) as e:
                logs.append(dict(template_id=h['template_id'], branch=h['ippe_branch'], reason='refinement_failed: '+str(e)))
        if cfg['reliability']['ranking'] in ('shared_reprojection','query_consensus'):
            result.diagnostics['shared_evidence_pool']=score_shared_evidence([h for h, _, _ in fitted if h['physical_valid']], camera,
                mode='query_consensus' if cfg['reliability']['ranking']=='query_consensus' else 'template_median', delta_px=cfg['matching']['ransac_threshold_px'])
        ranking_key = 'shared_reprojection_score' if cfg['reliability']['ranking'] in ('shared_reprojection','query_consensus') else 'point_error'
        valid_sorted = sorted([item for item in fitted if item[0]['physical_valid']], key=lambda x: x[0][ranking_key])
        for index, (h, c, ev) in enumerate(valid_sorted):
            h['uncertainty'] = estimate_uncertainty(h, c, camera, self.shell, ev, cfg, rng) if index < cfg['uncertainty']['max_candidates'] else None
        hypotheses = [h for h, _, _ in fitted]
        result.num_hypotheses = len(hypotheses)
        selected, status, reason = choose(hypotheses, cfg, self.risk_model)
        result.hypotheses = hypotheses
        result.decision_status, result.reason = status, reason
        if selected is None:
            return finish()
        result.ambiguity_flag = any(d['ambiguous'] for d in selected.get('hypothesis_disagreement', []))
        unassessed = [h for h in hypotheses if h.get('physical_valid') and not h.get('uncertainty')]
        if cfg['uncertainty']['enabled'] and unassessed and cfg['reliability']['rejection'] and status == 'ACCEPT':
            result.decision_status, result.reason = 'REJECT', 'uncertainty_budget_left_unassessed_valid_modes'
        if status == 'AMBIGUOUS':
            result.ambiguity_flag = True
            result.diagnostics['best_diagnostic_template'] = selected['template_id']
            # All possibilities remain in hypotheses; no single actionable pose is returned.
            return finish()
        result.pose_valid = True
        result.translation_mm = result.reference_center_mm = selected['t']
        result.rotation_matrix, result.rotation_vector = selected['R'], selected['rv']
        R, t = np.asarray(selected['R']), np.asarray(selected['t'])
        result.approach_normal = R[:, 2].tolist()
        result.inplane_direction = R[:, 0].tolist()
        result.tool_alignment_point_mm = None if self.shell.tool_offset is None else (R@self.shell.tool_offset+t).tolist()
        result.selected_template = selected['template_id']
        result.point_reprojection_error = selected['point_error']
        result.contour_error, result.line_error = selected['contour_error'], selected['line_error']
        result.pose_uncertainty = selected.get('uncertainty')
        probability = selected.get('calibrated_failure_probability')
        result.calibrated = probability is not None
        result.alignment_risk_score = probability if probability is not None else selected['diagnostic_risk_score']
        result.pose_confidence = None if probability is None else 1-probability
        result.center_raw_px = (camera.project(np.zeros((1, 3)), selected['rv'], t)[0] + origin_raw).tolist()
        result.diagnostics['alignment_risk_kind'] = 'calibrated_failure_probability' if result.calibrated else 'uncalibrated_diagnostic_score_not_probability'
        result.diagnostics['selected_initial_pose'] = selected['before']
        if self.shell.provisional:
            result.decision_status, result.reason = 'REJECT', 'provisional_physical_geometry_diagnostic_only'
            result.pose_confidence = None
            result.calibrated = False
        return finish()

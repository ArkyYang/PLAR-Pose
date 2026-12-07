"""Within-mode uncertainty, between-mode ambiguity, and explicitly calibrated risk."""
import copy
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import shift
from scipy.special import expit
from .geometry import initialize_ippe, point_degeneracy, pose_differences
from .optimize import refine
from .config import fingerprint

FEATURES = ['point_error', 'contour_error', 'line_error', 'outlier_fraction', 'uncovered_fraction',
            'center_uncertainty_mm', 'normal_uncertainty_deg', 'degeneracy', 'hypothesis_disagreement']


def estimate_uncertainty(candidate, corr, camera, shell, evidence, cfg, rng):
    u = cfg['uncertainty']
    if not u['enabled']:
        return None
    values, failures = [], 0
    c = copy.deepcopy(cfg)
    c['optimization']['max_nfev'] = u['max_nfev']
    for _ in range(u['repeats']):
        indices = rng.integers(len(corr['xyz']), size=len(corr['xyz'])) if u['bootstrap'] else np.arange(len(corr['xyz']))
        local = {**corr, 'xyz': corr['xyz'][indices], 'xy': corr['xy'][indices].copy(), 'quality': corr['quality'][indices]}
        local['xy'] += rng.normal(0, u['point_noise_sigma_px'], local['xy'].shape)
        if point_degeneracy(local['xyz']) < cfg['matching']['min_eigen_ratio']:
            failures += 1
            continue
        options = initialize_ippe(local['xyz'], local['xy'], camera, candidate['template_id'])
        if not options:
            failures += 1
            continue
        # Nearest initialized mode, not global best: do not disguise between-mode ambiguity as jitter.
        seed = min(options, key=lambda h: pose_differences(candidate, h)['rotation_deg'] +
                   pose_differences(candidate, h)['center_mm'] / max(np.linalg.norm(candidate['t']), 1))
        ev = copy.deepcopy(evidence)
        if ev is not None and ev.reliable:
            jitter = rng.normal(0, u['edge_shift_sigma_px'], 2)
            ev.distance_map = shift(ev.distance_map, [jitter[1], jitter[0]], order=1, mode='constant',
                                    cval=float(max(ev.distance_map.shape)), prefilter=False)
            for line in ev.line_constraints:
                line['offset'] -= float(line['normal'] @ jitter)
        try:
            fitted = refine(seed, local, camera, shell, ev, c)
            if fitted['physical_valid']:
                values.append(fitted)
            else:
                failures += 1
        except (ValueError, np.linalg.LinAlgError):
            failures += 1
    result = dict(requested=u['repeats'], successful=len(values), failures=failures, valid=len(values) >= u['min_successful'])
    if not values:
        return result
    centers = np.array([v['t'] for v in values])
    diff = [pose_differences(candidate, v) for v in values]
    result.update(center_rms_mm=float(np.sqrt(np.mean(np.sum((centers - centers.mean(0))**2, axis=1)))),
        center_max_from_nominal_mm=float(max(d['center_mm'] for d in diff)),
        depth_sd_mm=float(centers[:, 2].std(ddof=1)) if len(values) > 1 else None,
        normal_rms_deg=float(np.sqrt(np.mean([d['normal_deg']**2 for d in diff]))),
        direction_rms_deg=float(np.sqrt(np.mean([d['direction_deg']**2 for d in diff]))),
        rotation_rms_deg=float(np.sqrt(np.mean([d['rotation_deg']**2 for d in diff]))))
    if shell.tool_offset is not None:
        tool = np.array([np.asarray(v['R']) @ shell.tool_offset + v['t'] for v in values])
        result['tool_point_rms_mm'] = float(np.sqrt(np.mean(np.sum((tool-tool.mean(0))**2, axis=1))))
    return result


def risk_features(h):
    u = h.get('uncertainty') or {}
    uncertainty_missing = not u.get('valid', False)
    return dict(point_error=h['point_error'], contour_error=h.get('contour_error') or 0., line_error=h.get('line_error') or 0.,
        outlier_fraction=1-h['inlier_ratio'], uncovered_fraction=1-h['spatial_coverage'],
        center_uncertainty_mm=u.get('center_rms_mm', 100.) if not uncertainty_missing else 100.,
        normal_uncertainty_deg=u.get('normal_rms_deg', 90.) if not uncertainty_missing else 90.,
        degeneracy=1-min(1., h['degeneracy']), hypothesis_disagreement=h.get('risk_hypothesis_disagreement', 0.))


def diagnostic_score(h, cfg):
    f = risk_features(h)
    r = cfg['reliability']
    return float(sum(w * min(f[k] / r['diagnostic_scales'].get(k, 1.), 100.) for k, w in r['diagnostic_weights'].items()))


class RiskModel:
    def __init__(self, path, binding):
        self.data = None
        if path:
            self.data = json.loads(Path(path).read_text())
            if self.data.get('schema') != 'plar_alignment_risk_v1':
                raise ValueError('Unsupported alignment-risk artifact schema')
            if self.data.get('binding') != binding or self.data.get('features') != FEATURES:
                raise ValueError('Risk calibration does not match camera/shell/bank/config')
            if self.data.get('fit_split') != 'Calibration' or not self.data.get('independent_GT_verified'):
                raise ValueError('Invalid calibration provenance')
            for key in ['mean', 'scale', 'coefficients']:
                value = np.asarray(self.data.get(key), float)
                if value.shape != (len(FEATURES),) or not np.isfinite(value).all() or (key == 'scale' and np.any(value <= 0)):
                    raise ValueError('Invalid risk calibration coefficients or normalization')
            threshold = self.data.get('accept_failure_probability_at_most')
            if not np.isfinite(self.data.get('intercept', np.nan)) or (threshold is not None and not 0 <= threshold <= 1):
                raise ValueError('Invalid risk intercept/acceptance threshold')

    def predict(self, candidate):
        if self.data is None:
            return None
        f = np.array([risk_features(candidate)[k] for k in FEATURES])
        z = (f-np.array(self.data['mean'])) / self.data['scale']
        return float(expit(z @ self.data['coefficients'] + self.data['intercept']))


def score_shared_evidence(hypotheses, camera, mode="template_median", delta_px=3.):
    """Same, template-balanced geometric evidence for every candidate; no GT input."""
    pools = {}
    for h in hypotheses:
        c=h.get('correspondences_2d3d')
        if c and h['template_id'] not in pools:
            pools[h['template_id']]=c
    groups = {}
    if mode == 'query_consensus':
        for ident,c in sorted(pools.items()):
            seen=set()
            for xyz,xy,q in zip(c['points_mm'],c['observations_crop_px'],c.get('match_quality',[1.]*len(c['points_mm']))):
                key=tuple(np.round(xy,4))
                if key in seen:continue
                seen.add(key);groups.setdefault(key,[]).append((xyz,q,ident))
        points=np.array([np.median([x[0] for x in values],axis=0) for values in groups.values()])
        pixels=np.array(list(groups))
        weights=np.array([np.median([x[1] for x in values])*np.sqrt(len(values)) for values in groups.values()])
        weights=np.maximum(weights,1e-6)
    for h in hypotheses:
        scores=[]
        for ident,c in sorted(pools.items()):
            error=np.linalg.norm(camera.project(np.asarray(c['points_mm']),h['rv'],h['t'])-np.asarray(c['observations_crop_px']),axis=1)
            if len(error):scores.append(dict(template_id=ident,median_residual_px=float(np.median(error)),points=len(error)))
        h['shared_evidence'] = scores
        h['shared_reprojection_score'] = float(np.median([x['median_residual_px'] for x in scores])) if scores else None
        if mode == 'query_consensus' and len(groups):
            residual=np.linalg.norm(camera.project(points,h['rv'],h['t'])-pixels,axis=1)
            huber=np.where(residual<=delta_px,residual**2,2*delta_px*residual-delta_px**2)
            h['shared_reprojection_score']=float(np.sqrt(np.average(huber,weights=weights)))
            h['shared_evidence_kind']='unique_query_feature_consensus_Huber_RMS'
    return dict(mode=mode,templates=len(pools),unique_query_features=len(groups) if mode=='query_consensus' else None)



def choose(hypotheses, cfg, risk_model):
    plausible = [h for h in hypotheses if h.get('physical_valid')]
    if not plausible:
        return None, 'REJECT', 'no_physical_geometric_solution'
    r = cfg['reliability']
    for h in plausible:
        disagreement = []
        for other in plausible:
            if other is h or abs(other['point_error']-h['point_error']) > r['hypothesis_point_error_margin_px']:
                continue
            d = pose_differences(h, other)
            if d['center_mm'] <= r['duplicate_center_mm'] and d['rotation_deg'] <= r['duplicate_rotation_deg']:
                continue
            disagreement.append(max(d['center_mm']/r['disagreement_center_mm'], d['normal_deg']/r['disagreement_normal_deg'],
                                    d['direction_deg']/r['disagreement_direction_deg']))
        h['risk_hypothesis_disagreement'] = float(max(disagreement, default=0.))
    for h in plausible:
        h['diagnostic_risk_score'] = diagnostic_score(h, cfg)
        h['calibrated_failure_probability'] = risk_model.predict(h)
        h['alignment_features'] = risk_features(h)
    if r['ranking'] in ('shared_reprojection','query_consensus'):
        if any(h.get('shared_reprojection_score') is None for h in plausible):
            raise ValueError('Shared ranking requires common evidence scores')
        key = lambda h: h['shared_reprojection_score']
    elif r['ranking'] == 'reprojection':
        key = lambda h: h['point_error']
    else:
        key = lambda h: h['calibrated_failure_probability'] if h['calibrated_failure_probability'] is not None else h['diagnostic_risk_score']
    plausible.sort(key=lambda h: (key(h), h['point_error'], -h.get('num_inliers',0), h['template_id'], h['ippe_branch']))
    best = plausible[0]
    best['hypothesis_disagreement'] = []
    for other in plausible[1:]:
        d = pose_differences(best, other)
        duplicate = d['center_mm'] <= r['duplicate_center_mm'] and d['rotation_deg'] <= r['duplicate_rotation_deg']
        close_score = key(other) - key(best) <= r['ambiguity_score_margin']
        ambiguous = not duplicate and close_score and (d['center_mm'] > r['disagreement_center_mm'] or
            d['normal_deg'] > r['disagreement_normal_deg'] or d['direction_deg'] > r['disagreement_direction_deg'])
        best['hypothesis_disagreement'].append(dict(**d, duplicate_mode=duplicate, plausible=close_score, ambiguous=ambiguous,
                                                  other_template=other['template_id'], other_branch=other['ippe_branch']))
    if r['rejection'] and cfg['initialization']['multi_hypothesis'] and any(d['ambiguous'] for d in best['hypothesis_disagreement']):
        return best, 'AMBIGUOUS', 'multiple_plausible_metric_pose_modes'
    if not r['rejection']:
        return best, 'ACCEPT', 'geometric_only_no_rejection_ablation_not_a_calibrated_safety_guarantee'
    u = best.get('uncertainty') or {}
    if not u.get('valid', False):
        return best, 'REJECT', 'pose_uncertainty_unavailable_or_unstable'
    if risk_model.data is None:
        return best, 'REJECT', 'alignment_risk_not_calibrated_diagnostic_pose_only'
    threshold = risk_model.data.get('accept_failure_probability_at_most')
    if threshold is not None and best['calibrated_failure_probability'] <= threshold:
        return best, 'ACCEPT', 'calibrated_alignment_risk_below_threshold'
    return best, 'REJECT', 'alignment_risk_above_calibrated_threshold'

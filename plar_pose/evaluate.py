"""Offline evaluation against explicit, independent metric GT only."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from .geometry import check_rotation, pose_differences


def gt_pose(sample):
    return dict(R=check_rotation(sample['R_gt']).tolist(), t=np.asarray(sample['t_gt_mm'], float).tolist())


def pose_errors(prediction, sample):
    gt = gt_pose(sample)
    h = dict(R=prediction['rotation_matrix'], t=prediction['translation_mm'])
    d = pose_differences(h, gt)
    delta = np.array(h['t'])-gt['t']
    result = dict(center_error_mm=d['center_mm'], xy_error_mm=float(np.linalg.norm(delta[:2])),
        depth_error_mm=float(abs(delta[2])), normal_error_deg=d['normal_deg'], direction_error_deg=d['direction_deg'],
        so3_error_deg=d['rotation_deg'])
    before = prediction.get('diagnostics', {}).get('selected_initial_pose')
    if before:
        db = pose_differences(before, gt)
        result.update(center_before_mm=db['center_mm'], normal_before_deg=db['normal_deg'], direction_before_deg=db['direction_deg'],
            center_after_minus_before_mm=d['center_mm']-db['center_mm'],
            normal_after_minus_before_deg=d['normal_deg']-db['normal_deg'])
    if sample.get('tool_gt_mm') is not None and prediction.get('tool_alignment_point_mm') is not None:
        result['tool_error_mm'] = float(np.linalg.norm(np.array(prediction['tool_alignment_point_mm'])-sample['tool_gt_mm']))
    return result


def unsafe(errors, tolerances):
    required = {'center_mm': 'center_error_mm', 'normal_deg': 'normal_error_deg', 'direction_deg': 'direction_error_deg'}
    if any(not isinstance(tolerances.get(k), (int, float)) or tolerances[k] <= 0 for k in required):
        raise ValueError('Set explicit positive alignment tolerances before calibration/evaluation')
    result = any(errors[field] > tolerances[key] for key, field in required.items())
    if tolerances.get('tool_point_mm') is not None:
        if 'tool_error_mm' not in errors:
            raise ValueError('Tool tolerance specified without independently calibrated tool GT and offset')
        result |= errors['tool_error_mm'] > tolerances['tool_point_mm']
    return bool(result)


def read_gt(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema') != 'plar_pose_gt_v1' or data.get('frame_from') != 'F_shell' or data.get('frame_to') != 'F_camera' or data.get('units') != 'mm':
        raise ValueError('Explicit metric F_shell -> F_camera GT required')
    if data.get('independent_GT_verified') is not True:
        raise ValueError('Current visual Tag reference is provisional, not independent measured GT')
    if not data.get('shell_geometry_sha256'):
        raise ValueError('GT requires a frozen shell-frame geometry fingerprint')
    samples = data['samples']
    if len({s['image_id'] for s in samples}) != len(samples):
        raise ValueError('Duplicate GT image IDs')
    for s in samples:
        if s.get('valid'):
            check_rotation(s['R_gt'])
            t = np.asarray(s['t_gt_mm'], float)
            if t.shape != (3,) or not np.isfinite(t).all() or t[2] <= 0:
                raise ValueError('Invalid GT translation')
    return data


def binary_metrics(labels, scores):
    y, s = np.array(labels, int), np.array(scores, float)
    if len(np.unique(y)) != 2:
        return dict(AUROC=None, AUPRC=None, reason='requires_both_safe_and_unsafe_labels')
    n1, n0 = int(y.sum()), int((1-y).sum())
    auc = float((rankdata(s)[y == 1].sum()-n1*(n1+1)/2)/(n1*n0))
    order = np.argsort(-s, kind='stable'); y, s = y[order], s[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s)-1]
    cumulative = np.cumsum(y)[ends]; recall = cumulative/n1; precision = cumulative/(ends+1)
    ap = float(np.sum(np.diff(np.r_[0., recall])*precision))
    return dict(AUROC=auc, AUPRC=ap, AUPRC_definition='average_precision_step_integral_with_ties_grouped')


def evaluate(predictions, gt, tolerances):
    for p in predictions:
        if p.get('pose_valid') and p.get('diagnostics', {}).get('calibration_binding', {}).get('shell_sha256') != gt['shell_geometry_sha256']:
            raise ValueError('Prediction and GT do not refer to the same frozen shell frame')
    truth = {s['image_id']: s for s in gt['samples'] if s.get('valid')}
    pred = {p['image_id']: p for p in predictions}
    if len(pred) != len(predictions):
        raise ValueError('Duplicate prediction IDs')
    rows, accepted_bad, accepted, valid = [], 0, 0, 0
    for ident, sample in truth.items():
        p = pred.get(ident)
        row = dict(image_id=ident, group_id=sample.get('group_id'), pose_valid=False, accepted=False, failure=True)
        if p and p['pose_valid']:
            row.update(pose_errors(p, sample), pose_valid=True, accepted=p['decision_status'] == 'ACCEPT',
                       risk_score=p.get('alignment_risk_score'))
            row['failure'] = unsafe(row, tolerances)
            valid += 1; accepted += row['accepted']; accepted_bad += row['accepted'] and row['failure']
        rows.append(row)
    total = len(rows)
    ranked = sorted([r for r in rows if r.get('risk_score') is not None], key=lambda r: r['risk_score'])
    ends = [i for i in range(len(ranked)) if i == len(ranked)-1 or ranked[i+1]['risk_score'] != ranked[i]['risk_score']]
    curve = [dict(coverage_over_all_GT=(i+1)/max(total, 1), empirical_unsafe_fraction=float(np.mean([r['failure'] for r in ranked[:i+1]]))) for i in ends]
    metrics = dict(valid_GT_images=total, predictions_missing=sum(k not in pred for k in truth),
        pose_valid_rate=valid/max(total, 1), acceptance_coverage=accepted/max(total, 1),
        false_acceptance_rate=accepted_bad/accepted if accepted else None,
        false_acceptance_rate_definition='unsafe accepted / all accepted',
        unsafe_acceptance_rate=accepted_bad/sum(r['failure'] for r in rows) if any(r['failure'] for r in rows) else None,
        risk_coverage_curve=curve, ranking_images=len(ranked), latency_mean_seconds=float(np.mean([p['latency_seconds'] for p in predictions])) if predictions else None)
    fields = ['center_error_mm','xy_error_mm','depth_error_mm','normal_error_deg','direction_error_deg','so3_error_deg',
              'center_before_mm','center_after_minus_before_mm','normal_after_minus_before_deg','tool_error_mm']
    for subset, rs in [('all_valid', [r for r in rows if r['pose_valid']]), ('accepted', [r for r in rows if r['accepted']])]:
        metrics[subset] = {field:dict(mean=float(np.mean([r[field] for r in rs if field in r])),
              median=float(np.median([r[field] for r in rs if field in r]))) for field in fields if any(field in r for r in rs)}
    metrics.update(binary_metrics([r['failure'] for r in ranked], [r['risk_score'] for r in ranked]))
    return metrics, rows


def evaluate_continuous(predictions, gt):
    """Continuous pose errors only; no invented safety tolerances or binary labels."""
    samples = gt['samples']
    if len({s['image_id'] for s in samples}) != len(samples):
        raise ValueError('Duplicate GT image IDs')
    pred = {p['image_id']: p for p in predictions}
    if len(pred) != len(predictions):
        raise ValueError('Duplicate prediction IDs')
    rows = []
    for sample in samples:
        ident = sample['image_id']; p = pred.get(ident)
        row = dict(image_id=ident, group_id=sample.get('group_id'), GT_valid=bool(sample.get('valid')),
                   GT_reason=sample.get('reason'), prediction_present=p is not None,
                   pose_valid=False, accepted=False, decision_status=p.get('decision_status') if p else 'MISSING',
                   prediction_reason=p.get('reason') if p else 'missing_prediction')
        if sample.get('valid') and p and p.get('pose_valid'):
            if p.get('diagnostics', {}).get('calibration_binding', {}).get('shell_sha256') != gt['shell_geometry_sha256']:
                raise ValueError('Prediction and GT do not refer to the same frozen shell frame')
            row.update(pose_errors(p, sample), pose_valid=True, accepted=p['decision_status'] == 'ACCEPT')
        rows.append(row)
    truth = [r for r in rows if r['GT_valid']]
    valid = [r for r in truth if r['pose_valid']]
    fields = ['center_error_mm', 'xy_error_mm', 'depth_error_mm', 'normal_error_deg',
              'direction_error_deg', 'so3_error_deg', 'center_before_mm',
              'normal_before_deg', 'direction_before_deg', 'center_after_minus_before_mm',
              'normal_after_minus_before_deg', 'tool_error_mm']
    def stats(selected):
        result = {}
        for field in fields:
            values = np.array([r[field] for r in selected if field in r], float)
            if len(values):
                result[field] = dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                    p90=float(np.percentile(values, 90)), p95=float(np.percentile(values, 95)), max=float(values.max()))
        return result
    return dict(evaluation_mode='continuous_only', input_GT_images=len(samples), valid_GT_images=len(truth),
        invalid_GT_images=len(samples)-len(truth), predictions_missing=sum(not r['prediction_present'] for r in truth),
        evaluable_pose_images=len(valid),
        pose_valid_rate_over_valid_GT=len(valid)/len(truth) if truth else None,
        acceptance_coverage_over_valid_GT=sum(r['accepted'] for r in valid)/len(truth) if truth else None,
        all_geometrically_valid=stats(valid), accepted=stats([r for r in valid if r['accepted']]),
        rejected_diagnostic_poses_included_in_all_valid=True,
        engineering_tolerances_applied=False, safety_or_failure_probability_claimed=False,
        latency_mean_seconds=float(np.mean([p['latency_seconds'] for p in predictions])) if predictions else None), rows

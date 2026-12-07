"""Five pose metrics used in the paper."""
import numpy as np
from plar_pose.evaluate import evaluate_continuous

FIELDS = ['center_error_mm', 'normal_error_deg', 'direction_error_deg',
          'center_error_px', 'image_direction_error_deg']


def errors(predictions, gt, camera):
    metrics, rows = evaluate_continuous(predictions, gt)
    by_id = {p['image_id']: p for p in predictions}
    truth = {g['image_id']: g for g in gt['samples']}
    for r in rows:
        if not r['pose_valid']:
            continue
        p, g = by_id[r['image_id']], truth[r['image_id']]
        R, t, G, u = np.array(p['rotation_matrix']), np.array(p['translation_mm']), np.array(g['R_gt']), np.array(g['t_gt_mm'])
        xy = camera.project([t, t + R[:, 0]], np.zeros(3), np.zeros(3))
        uv = camera.project([u, u + G[:, 0]], np.zeros(3), np.zeros(3))
        r['center_error_px'] = float(np.linalg.norm(xy[0] - uv[0]))
        a = np.degrees(np.arctan2(*(xy[1] - xy[0])[::-1]))
        b = np.degrees(np.arctan2(*(uv[1] - uv[0])[::-1]))
        r['image_direction_error_deg'] = float(abs((a - b + 180) % 360 - 180))
    return metrics, rows


def statistics(rows):
    return {field: dict(mean=float(np.mean([r[field] for r in rows])),
                        p90=float(np.percentile([r[field] for r in rows], 90)),
                        max=float(max(r[field] for r in rows))) for field in FIELDS} if rows else {}

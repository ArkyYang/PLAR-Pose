"""Run registered pose estimation from prepared crops, or evaluate saved predictions."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yaml

from paper_metrics import errors, statistics
from plar_pose.config import deep_update, load_config, sha
from plar_pose.evaluate import read_gt
from plar_pose.geometry import Camera
from plar_pose.io import write_json
from plar_pose.pipeline import PLARPoseEstimator
from plar_pose.types import PLARPoseResult
from plar_pose_development.estimator import RegisteredReferenceEstimator

CONFIG = Path(__file__).resolve().parent / 'configs/registered.yaml'
PATCHES = {
    'A0': {},
    'A1': {'initialization': {'multi_template': False}},
    'A2': {'reliability': {'ranking': 'reprojection'}},
    'A3': {'optimization': {'contour_weight': 0.0}},
    'A4': {'optimization': {'line_weight': 0.0}},
    'A5': {'optimization': {'contour_weight': 0.0, 'line_weight': 0.0}},
    'A6': {'optimization': {'enabled': False}},
    'A7': {},
}


def read_crops(path):
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'plar_online_crop_manifest_v1':
        raise ValueError('Expected plar_online_crop_manifest_v1')
    samples = manifest['samples']
    if not samples or len({row['image_id'] for row in samples}) != len(samples):
        raise ValueError('Expected a nonempty manifest with unique image IDs')
    allowed = {'image_id', 'image_path', 'image_sha256', 'roi_origin_raw_px',
               'split', 'group_id', 'isolation_verified', 'isolation_provenance', 'detection_failed'}
    for row in samples:
        if set(row) - allowed or type(row.get('isolation_verified')) is not bool:
            raise ValueError('Unexpected crop fields or invalid isolation flag')
    return samples


def estimate(args):
    if args.variant != 'A7' and args.fallback_templates is None:
        raise ValueError('--fallback-templates is required for A0–A6')
    samples = read_crops(args.inputs)
    config = deep_update(load_config(CONFIG, 'B4'), PATCHES[args.variant])
    config.update(camera=str(args.camera.resolve()), shell_geometry=str(args.shell.resolve()),
                  template_bank=str(args.templates.resolve()), variants={'B4': {}})
    predictions = []
    with TemporaryDirectory() as temporary:
        if args.variant == 'A7':
            estimator = PLARPoseEstimator(config)
            if estimator.errors:
                raise ValueError('; '.join(estimator.errors))
        else:
            fallback_config = Path(temporary) / 'fallback.yaml'
            fallback_config.write_text(yaml.safe_dump(deep_update(
                config, {'template_bank': str(args.fallback_templates.resolve())})))
            config['development_refinement']['fallback_config'] = str(fallback_config)
            estimator = RegisteredReferenceEstimator(config)
        for row in samples:
            ident = row['image_id']
            if row.get('detection_failed'):
                result = PLARPoseResult(image_id=ident, reason='detector_no_bbox')
            else:
                image_path = args.inputs.resolve().parent / row['image_path']
                if not image_path.is_file() or sha(image_path) != row['image_sha256']:
                    raise ValueError(f'Missing crop or SHA-256 mismatch: {ident}')
                crop = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                result = estimator.estimate(crop, ident, row['roi_origin_raw_px'],
                                            row['isolation_verified'])
            predictions.append(result.to_dict())
    write_json(args.output, predictions)


def evaluate(args):
    predictions = json.loads(args.predictions.read_text())
    gt = read_gt(args.ground_truth)
    if not {p['image_id'] for p in predictions} <= {g['image_id'] for g in gt['samples']}:
        raise ValueError('A prediction ID is absent from the ground-truth cohort')
    metrics, rows = errors(predictions, gt, Camera.load(args.camera))
    valid = [row for row in rows if row['pose_valid']]
    write_json(args.output, {
        'outputs': sum(p['pose_valid'] for p in predictions),
        'inputs': len(gt['samples']),
        'evaluable': len(valid),
        'paper_metrics': statistics(valid),
        'summary': metrics,
        'per_image': rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    pose = commands.add_parser('estimate', help='Estimate poses from hash-verified crops')
    pose.set_defaults(run=estimate)
    for name in ['inputs', 'camera', 'shell', 'templates', 'output']:
        pose.add_argument(f'--{name}', type=Path, required=True)
    pose.add_argument('--fallback-templates', type=Path)
    pose.add_argument('--variant', choices=PATCHES, default='A0')
    metrics = commands.add_parser('evaluate', help='Score saved predictions offline')
    metrics.set_defaults(run=evaluate)
    for name in ['predictions', 'ground-truth', 'camera', 'output']:
        metrics.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()

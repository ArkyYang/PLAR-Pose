"""Registered reference geometry with a declared, GT-free legacy failure fallback."""
import copy
import time
from pathlib import Path

from plar_pose.config import ROOT, load_config, resolve, sha, fingerprint
from plar_pose.pipeline import PLARPoseEstimator


class RegisteredReferenceEstimator:
    def __init__(self, config):
        self.cfg = copy.deepcopy(config)
        old = load_config(resolve(config['development_refinement']['fallback_config']), 'B4')
        # This candidate changes reference registration and failure routing only.
        for key in ['camera', 'shell_geometry', 'detector', 'features', 'matching',
                    'initialization', 'contours', 'optimization', 'uncertainty', 'reliability']:
            if old[key] != config[key]:
                raise ValueError('Unexpected change outside registered bank: ' + key)
        self.primary, self.legacy = PLARPoseEstimator(config), PLARPoseEstimator(old)
        if self.primary.errors or self.legacy.errors:
            raise ValueError('Calibration error must not trigger an undocumented fallback: ' +
                             ';'.join(self.primary.errors + self.legacy.errors))
        self.record = dict(version='reference_registration_with_frozen_failure_fallback_v1',
            registered_template_bank_sha256=sha(resolve(config['template_bank'])),
            fallback_template_bank_sha256=sha(resolve(old['template_bank'])),
            candidate_config_sha256=fingerprint(config),
            implementation_sha256=sha(__file__), query_GT_or_Tag_pose_used=False)

    def estimate(self, roi, image_id='', origin_raw=(0, 0), isolation_verified=False):
        start = time.perf_counter()
        result = self.primary.estimate(roi, image_id, origin_raw, isolation_verified)
        route = 'registered_reference'
        primary_reason = result.reason
        if not result.pose_valid and result.reason == 'no_physical_geometric_solution':
            fallback = self.legacy.estimate(roi, image_id, origin_raw, isolation_verified)
            if fallback.pose_valid:
                result = fallback
                route = 'frozen_reference_geometric_failure_fallback'
                result.reason = 'geometric_only_registered_reference_failed_frozen_reference_fallback'
            else:
                result.diagnostics['fallback_failure_reason'] = fallback.reason
        result.diagnostics['development_reference_registration'] = dict(
            **self.record, route=route, primary_reason=primary_reason,
            old_mapping_retained_only_on_online_geometric_failure=route != 'registered_reference',
            no_GT_or_image_id_based_selection=True)
        result.latency_seconds = time.perf_counter() - start
        return result

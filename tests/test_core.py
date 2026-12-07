"""Synthetic implementation checks. No real measurement accuracy claims."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from plar_pose.config import load_config, sha
from plar_pose.types import CalibrationError
from plar_pose.geometry import Camera, initialize_ippe, pose_to_plane_mapping, map_to_plane, pose_differences, rigid_transform
from plar_pose.shell import Shell
from plar_pose.features import geometric_filter, TemplateBank, planar_mask
from plar_pose.contours import extract_edges, build_evidence
from plar_pose.optimize import objective, refine
from plar_pose.reliability import choose, RiskModel, estimate_uncertainty, score_shared_evidence
from plar_pose.pipeline import PLARPoseEstimator
from plar_pose.evaluate import binary_metrics


def front_rotation(delta=(.12, -.08, .04)):
    return Rotation.from_rotvec(delta).as_matrix() @ np.diag([1., -1., -1.])


def shell_data():
    return dict(frame='F_shell', units='mm', metric_status='synthetic_known_geometry', physical_scale_verified=True,
        measured_dimensions_mm=dict(width=80., height=100.), center_definition='diagonal_intersection',
        outer_contour_mm=[[-40,50,0],[40,50,0],[40,-50,0],[-40,-50,0]], outer_contour_verified=True,
        line_segments_mm=[], valid_plane_regions_mm=[[[-40,50],[40,50],[40,-50],[-40,-50]]],
        excluded_plane_regions_mm=[[[-8,18],[8,18],[8,-18],[-8,-18]]], regions_verified=True,
        tool_offset_shell_mm=[0,0,12])


def scene_points(camera, R, t, seed=5, n=60):
    rng=np.random.default_rng(seed)
    obj=np.column_stack([rng.uniform(-35,35,n),rng.uniform(-45,45,n),np.zeros(n)])
    rv=cv2.Rodrigues(R)[0].ravel();xy=camera.project(obj,rv,t)
    return dict(xyz=obj,xy=xy,quality=np.ones(n),num_inliers=n,total_matches=n,inlier_ratio=1.,coverage=.65,
                occupied_grids=9,degeneracy=.5,filter_model='homography',template_id='T0')


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_config();self.camera=Camera(np.array([[900.,0,400],[0,900,300],[0,0,1]]),np.zeros(5),800,600)
        self.shell=Shell(shell_data());self.R=front_rotation();self.t=np.array([8.,-5.,320.])
        self.corr=scene_points(self.camera,self.R,self.t)

    def test_shared_ranking_uses_same_evidence_and_not_own_fit_score(self):
        cfg=copy.deepcopy(self.cfg);cfg['reliability'].update(ranking='shared_reprojection',rejection=False)
        seed=min(initialize_ippe(self.corr['xyz'],self.corr['xy'],self.camera),key=lambda h:h['point_error'])
        noopt=copy.deepcopy(cfg);noopt['optimization']['enabled']=False
        good=refine(seed,self.corr,self.camera,self.shell,None,noopt)
        good['point_error']=4.;good['template_id']='good';good['ippe_branch']=0
        good['correspondences_2d3d']=dict(points_mm=self.corr['xyz'].tolist(),observations_crop_px=self.corr['xy'].tolist())
        bad=copy.deepcopy(good);bad['t'][0]+=12;bad['template_id']='bad';bad['point_error']=.01
        for hs in [[good,bad],[copy.deepcopy(bad),copy.deepcopy(good)]]:
            score_shared_evidence(hs,self.camera,mode='query_consensus')
            cfg['reliability']['ranking']='query_consensus'
            selected,status,_=choose(hs,cfg,RiskModel(None,None))
            self.assertEqual(selected['template_id'],'good')
            self.assertEqual(status,'ACCEPT')
            self.assertEqual(len(selected['shared_evidence']),2)

    def test_noiseless_metric_pose(self):
        options=initialize_ippe(self.corr['xyz'],self.corr['xy'],self.camera)
        target=dict(R=self.R.tolist(),t=self.t.tolist())
        best=min(options,key=lambda c:c['point_error'])
        d=pose_differences(best,target)
        self.assertLess(d['center_mm'],1e-6);self.assertLess(d['rotation_deg'],1e-5)

    def test_two_planar_branches_preserved(self):
        options=initialize_ippe(self.corr['xyz'],self.corr['xy'],self.camera)
        self.assertEqual(len(options),2);self.assertEqual({p['ippe_branch'] for p in options},{0,1})

    def test_noise_and_nonplanar_mismatches_rejected(self):
        rng=np.random.default_rng(12);corr=copy.deepcopy(self.corr)
        corr['xy']+=rng.normal(0,.15,corr['xy'].shape)
        elevated=corr['xyz'][:12].copy();elevated[:,2]=80
        corr['xy'][:12]=self.camera.project(elevated,cv2.Rodrigues(self.R)[0],self.t)+[40.,-40.]
        filtered=geometric_filter(corr,self.camera,self.shell,self.cfg['matching'],'homography')
        self.assertIsNotNone(filtered)
        self.assertFalse(set(filtered['inlier_indices'])&set(range(12)))
        best=min(initialize_ippe(filtered['xyz'],filtered['xy'],self.camera),key=lambda h:h['point_error'])
        self.assertLess(np.linalg.norm(np.array(best['t'])-self.t),1.)

    def test_affine_filter_exists_without_becoming_metric_pose(self):
        corr=scene_points(self.camera,np.diag([1.,-1.,-1.]),self.t)
        filtered=geometric_filter(corr,self.camera,self.shell,self.cfg['matching'],'affine')
        self.assertIsNotNone(filtered);self.assertIn('image_filter_H',filtered)
        self.assertEqual(len(initialize_ippe(filtered['xyz'],filtered['xy'],self.camera)),2)

    def test_points_contour_residual_gradient_and_fallback(self):
        true=dict(rv=cv2.Rodrigues(self.R)[0].ravel().tolist(),t=self.t.tolist())
        gray=np.zeros((600,800),np.uint8)
        poly=np.rint(self.camera.project(self.shell.outer,true['rv'],self.t)).astype(np.int32)
        cv2.polylines(gray,[poly],True,255,2)
        raw=extract_edges(gray,self.cfg['contours']);ev=build_evidence(raw,self.shell,self.camera,true,self.cfg['contours'])
        self.assertTrue(ev.reliable)
        x=np.r_[true['rv'],self.t];f=lambda z:objective(z,self.corr,self.camera,self.shell,ev,self.cfg,self.cfg['initialization'])
        jac=np.column_stack([(f(x+np.eye(6)[i]*1e-5)-f(x-np.eye(6)[i]*1e-5))/(2e-5) for i in range(6)])
        self.assertTrue(np.isfinite(jac).all());self.assertGreater(np.linalg.norm(jac),0)
        pert=dict(template_id='T0',ippe_branch=0,rv=(x[:3]+[.01,-.01,0]).tolist(),t=(self.t+[.3,0,1]).tolist())
        fit=refine(pert,self.corr,self.camera,self.shell,ev,self.cfg)
        self.assertLess(np.linalg.norm(fit['refinement']['residuals_after']),np.linalg.norm(fit['refinement']['residuals_before']))
        blank=build_evidence(extract_edges(np.zeros_like(gray),self.cfg['contours']),self.shell,self.camera,true,self.cfg['contours'])
        self.assertFalse(blank.reliable)
        fit=refine(pert,self.corr,self.camera,self.shell,blank,self.cfg);self.assertIsNone(fit['contour_error'])

    def test_all_templates_share_physical_frame(self):
        points=self.shell.outer
        for R,t in [(self.R,self.t),(front_rotation((.3,.15,-.2)),np.array([-12.,8.,400.]))]:
            pixels=self.camera.project(points,cv2.Rodrigues(R)[0],t)
            recovered=map_to_plane(self.camera,pixels,pose_to_plane_mapping(R,t))
            np.testing.assert_allclose(recovered,points,atol=1e-7)

    def test_crop_intrinsics_and_rigid_transform(self):
        rv=cv2.Rodrigues(self.R)[0]
        cropped=self.camera.cropped([100,80],600,450)
        np.testing.assert_allclose(cropped.project(self.corr['xyz'],rv,self.t),self.corr['xy']-[100,80],atol=1e-7)
        T=np.eye(4);T[:3,3]=[2,4,10];R,t=rigid_transform(self.R,self.t,T)
        np.testing.assert_allclose(R,self.R);np.testing.assert_allclose(t,self.t+self.R@[2,4,10])

    def test_missing_K_D_geometry_and_correspondences(self):
        with self.assertRaises(ValueError):Camera(self.camera.K,None,800,600)
        bad=shell_data();bad['physical_scale_verified']=False
        with self.assertRaises(ValueError):Shell(bad)
        cfg=copy.deepcopy(self.cfg);cfg['camera']='/tmp/not-a-plar-camera.json'
        estimate=PLARPoseEstimator(cfg).estimate(np.zeros((100,100),np.uint8),isolation_verified=True)
        self.assertEqual(estimate.decision_status,'INSUFFICIENT_CALIBRATION');self.assertIsNone(estimate.translation_mm)
        self.assertEqual(initialize_ippe(np.zeros((4,3)),np.zeros((4,2)),self.camera),[])

    def test_marker_uncertified_roi_never_reaches_matching(self):
        estimator=PLARPoseEstimator(self.cfg)
        with patch('plar_pose.pipeline.sift',side_effect=AssertionError('SIFT must not see marker ROI')):
            result=estimator.estimate(np.zeros((200,200),np.uint8),isolation_verified=False)
        self.assertEqual(result.decision_status,'REJECT');self.assertFalse(result.pose_valid)

    def test_uncertainty_and_uncalibrated_probability(self):
        h=min(initialize_ippe(self.corr['xyz'],self.corr['xy'],self.camera,'T0'),key=lambda x:x['point_error'])
        fitted=refine(h,self.corr,self.camera,self.shell,None,self.cfg)
        self.cfg['uncertainty'].update(repeats=4,min_successful=2,max_nfev=15)
        fitted['uncertainty']=estimate_uncertainty(fitted,self.corr,self.camera,self.shell,None,self.cfg,np.random.default_rng(42))
        self.assertTrue(fitted['uncertainty']['valid'])
        selected,status,reason=choose([fitted],self.cfg,RiskModel(None,None))
        self.assertEqual(status,'REJECT');self.assertIsNone(selected['calibrated_failure_probability'])
        self.assertIn('not_calibrated',reason)

    def test_between_hypotheses_ambiguity_not_within_mode_jitter(self):
        h=refine(min(initialize_ippe(self.corr['xyz'],self.corr['xy'],self.camera,'T0'),key=lambda x:x['point_error']),self.corr,self.camera,self.shell,None,self.cfg)
        h['uncertainty']=dict(valid=True,center_rms_mm=.01,normal_rms_deg=.01)
        b=copy.deepcopy(h);b['R']=(Rotation.from_rotvec([0,0,.5]).as_matrix()@np.array(h['R'])).tolist()
        best,status,reason=choose([h,b],self.cfg,RiskModel(None,None))
        self.assertEqual(status,'AMBIGUOUS');self.assertTrue(best['hypothesis_disagreement'][0]['ambiguous'])

    def test_binary_metrics_ties(self):
        self.assertAlmostEqual(binary_metrics([0,1,0,1],[.1,.9,.2,.8])['AUROC'],1.)
        self.assertAlmostEqual(binary_metrics([0,1],[.5,.5])['AUROC'],.5)
        self.assertIsNone(binary_metrics([0,0],[.1,.2])['AUPRC'])


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.path=Path(cls.temp.name)
        cls.cfg=load_config(variant='B1')
        cls.cam=Camera(np.array([[900.,0,400],[0,900,300],[0,0,1]]),np.zeros(5),800,600)
        data=shell_data();(cls.path/'shell.yaml').write_text(yaml.safe_dump(data))
        camera=dict(camera_matrix=cls.cam.K.tolist(),dist_coeffs=cls.cam.D.tolist(),image_width=800,image_height=600)
        (cls.path/'camera.json').write_text(json.dumps(camera))
        rng=np.random.default_rng(42);texture=rng.integers(0,255,(400,320),np.uint8)
        texture=cv2.GaussianBlur(texture,(3,3),.6)
        for i in range(50):cv2.circle(texture,tuple(rng.integers([6,6],[314,394])),int(rng.integers(2,8)),int(rng.integers(0,255)),-1)
        cls.texture=texture
        records=[]
        for i,R in enumerate([np.diag([1.,-1.,-1.]),front_rotation((.2,-.1,.1))]):
            image=cls.render(R,[0,0,320]);p=cls.path/f'T{i}.png';cv2.imwrite(str(p),image)
            records.append(dict(id=f'T{i}',canonical=i==0,image_path=str(p),image_sha256=sha(p),isolation_verified=True,plane_regions_verified=True,mapping_verified=True,
                camera=dict(K=cls.cam.K.tolist(),D=cls.cam.D.tolist(),width=800,height=600),mapping_input_space='undistorted_normalized_camera',
                image_to_shell_plane_H=pose_to_plane_mapping(R,[0,0,320]).tolist(),metric_status='synthetic_known_geometry'))
        (cls.path/'bank.yaml').write_text(yaml.safe_dump(dict(frame='F_shell',templates=records)))
        cls.cfg.update(camera=str(cls.path/'camera.json'),shell_geometry=str(cls.path/'shell.yaml'),template_bank=str(cls.path/'bank.yaml'))
        cls.cfg['features']['descriptor_support_radius_factor']=1.5
        cls.cfg['matching'].update(min_coverage=.03,min_matches=6,min_inliers=5,min_occupied_grids=2)
        cls.estimator=PLARPoseEstimator(cls.cfg)

    @classmethod
    def render(cls,R,t):
        outer=np.array(shell_data()['outer_contour_mm'])
        target=cls.cam.project(outer,cv2.Rodrigues(R)[0],np.array(t)).astype(np.float32)
        src=np.array([[0,0],[319,0],[319,399],[0,399]],np.float32)
        H=cv2.getPerspectiveTransform(src,target)
        return cv2.warpPerspective(cls.texture,H,(800,600),borderValue=180)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_reference_regions_exclude_feature_support(self):
        self.assertFalse(self.estimator.errors,self.estimator.errors)
        for template in self.estimator.bank.templates:
            self.assertGreater(len(template['xyz']),10)
            self.assertTrue(self.estimator.shell.contains(template['xyz']).all())
            self.assertFalse(np.any((abs(template['xyz'][:,0])<8)&(abs(template['xyz'][:,1])<18)))

    def test_view_specific_support_limits_only_annotated_template(self):
        from plar_pose.features import TemplateBank
        records=yaml.safe_load((self.path/'bank.yaml').read_text())
        records['templates'][0]['valid_polygons_crop_px']=[[[0,0],[399,0],[399,599],[0,599]]]
        records['templates'][0]['excluded_polygons_crop_px']=[]
        path=self.path/'view_support_bank.yaml';path.write_text(yaml.safe_dump(records))
        bank=TemplateBank(path,self.estimator.shell,self.cfg)
        self.assertTrue(bank.templates[0]['kp'])
        self.assertTrue(all(k.pt[0]<400 for k in bank.templates[0]['kp']))
        self.assertLess(len(bank.templates[0]['kp']),len(self.estimator.bank.templates[0]['kp']))
        np.testing.assert_array_equal(bank.templates[1]['des'],self.estimator.bank.templates[1]['des'])
        records['templates'][0]['valid_polygons_crop_px']=[]
        path.write_text(yaml.safe_dump(records))
        with self.assertRaises(CalibrationError):
            TemplateBank(path,self.estimator.shell,self.cfg)

    def test_real_pipeline_on_synthetic_render_without_Tag_code(self):
        R=front_rotation((.1,-.1,.12));t=np.array([3.,-2.,330.]);query=self.render(R,t)
        with patch('cv2.aruco.ArucoDetector',side_effect=AssertionError('No online Tag detection')):
            result=self.estimator.estimate(query,'synthetic_query',isolation_verified=True)
        self.assertTrue(result.pose_valid,result.to_dict());self.assertIsNone(result.pose_confidence)
        self.assertEqual(result.output_coordinate_frame,'F_camera')
        self.assertEqual(result.units['rotation_vector'],'radians')
        self.assertLess(np.linalg.norm(np.array(result.translation_mm)-t),3.)
        self.assertIsNotNone(result.tool_alignment_point_mm)
        self.assertEqual(result.diagnostics['alignment_risk_kind'],'uncalibrated_diagnostic_score_not_probability')

    def test_full_multitemplate_joint_pipeline(self):
        cfg=load_config(variant='Full')
        for key in ['camera','shell_geometry','template_bank','features','matching']:cfg[key]=copy.deepcopy(self.cfg[key])
        cfg['uncertainty'].update(repeats=3,min_successful=1,max_nfev=20)
        estimator=PLARPoseEstimator(cfg)
        query=self.render(front_rotation((.12,-.08,.1)),[2.,-1.,330.])
        result=estimator.estimate(query,'synthetic_full',isolation_verified=True)
        self.assertGreaterEqual(result.num_hypotheses,2,result.to_dict())
        self.assertEqual({h['template_id'] for h in result.hypotheses},{'T0','T1'})
        self.assertTrue(any(h.get('uncertainty',{}).get('valid') for h in result.hypotheses if h.get('uncertainty')))
        self.assertTrue(all('residuals_before' in h['refinement'] for h in result.hypotheses))
        self.assertIn(result.decision_status,['REJECT','AMBIGUOUS'])
        self.assertIsNone(result.pose_confidence)
        json.dumps(result.to_dict(),allow_nan=False)

    def test_blank_ROI_does_not_produce_pose(self):
        result=self.estimator.estimate(np.zeros((600,800),np.uint8),isolation_verified=True)
        self.assertFalse(result.pose_valid);self.assertIsNone(result.translation_mm)
        self.assertEqual(result.reason,'insufficient_ROI_texture_features')


if __name__=='__main__':unittest.main()

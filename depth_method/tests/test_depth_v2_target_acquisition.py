from copy import deepcopy
import numpy as np
import pytest

from rgbd_v2.target_acquisition import TargetAcquisition,configure


def parameters(mode='center'):
    return dict(revision='rgbd-v2-target-acquisition-v1',enabled=True,mode=mode,categories=['board'],
        confirmation_observations=3,writes_free_map=False,motion_authority=False,semantic_period_s=.25,
        hold_s=2.,maximum_s=6.,turn_rate_rad_s=.16,maximum_turn_rad=.35,maximum_attempts=2)


def test_center_brakes_then_turns_in_place_then_samples():
    a=TargetAcquisition(parameters());a.begin(0,np.zeros(3),10,0,.25)
    assert np.array_equal(a.command(.1,np.zeros(3),False,np.zeros(3),False,10),[0,0])
    request=a.command(.2,np.zeros(3),True,np.zeros(3),False,10)
    assert request[0]==0 and 0<request[1]<=.16
    assert np.array_equal(a.command(1,[0,0,.24],False,np.zeros(3),False,11),[0,0])
    a.command(1.1,[0,0,.24],True,np.zeros(3),False,11)
    assert a.command(3.2,[0,0,.24],True,np.zeros(3),False,14) is None
    assert a.active is None and a.last['status']=='acquisition_samples_complete_unconfirmed'


def test_deadline_does_not_follow_new_detections():
    a=TargetAcquisition(parameters());a.begin(10,np.zeros(3),100,0,.25)
    assert a.command(16.1,np.zeros(3),True,np.zeros(3),False,150) is None
    assert a.consumed==150 and a.last['status']=='bounded_acquisition_timeout'


def test_actual_anchor_completion_ends_observation_without_fake_confirmation():
    a=TargetAcquisition(parameters());a.begin(0,np.zeros(3),10,0,.25)
    assert a.command(.5,np.zeros(3),True,np.zeros(3),True,15) is None
    assert not a.last['target_confirmation_overridden'] and not a.last['motion_authority']


def test_graph_correction_is_not_physical_translation_drift():
    a=TargetAcquisition(parameters());a.begin(0,np.zeros(3),10,0,.25)
    result=a.command(.2,[1,2,.1],True,np.array([1,2,.1]),False,11)
    assert result is not None and result[0]==0
    assert a.command(.3,[1.1,2,.1],True,np.array([1,2,.1]),False,12) is None
    assert a.last['status']=='acquisition_translation_drift'


def test_explicit_configuration_changes_confirmation_only_when_enabled():
    c=dict(perception=dict(confirmation_observations=3),development=dict(stage2_navigation=dict(depth_v2={})))
    assert configure(deepcopy(c))==c
    c['development']['stage2_navigation']['depth_v2']['target_acquisition']=parameters()
    assert configure(deepcopy(c))['perception']['confirmation_observations']==3
    c['development']['stage2_navigation']['depth_v2']['target_acquisition']['confirmation_observations']=2
    assert configure(deepcopy(c))['perception']['confirmation_observations']==2
    c['development']['stage2_navigation']['depth_v2']['target_acquisition']['writes_free_map']=True
    with pytest.raises(ValueError):configure(c)


def test_prompt_override_is_explicit_and_does_not_replace_surface_prompt():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from femto_dev.semantics import StationSAM
    prompts=[]
    class Processor:
        def set_image(self,image):return None
        def set_text_prompt(self,state,prompt):prompts.append(prompt);return prompt
    s=StationSAM.__new__(StationSAM)
    s.config={'development':{'stage2_navigation':{'semantic_experiment':{'enabled':True,'target_prompts':{'board':['wooden cutting board']}}}}}
    s.model=SimpleNamespace(torch=SimpleNamespace(inference_mode=nullcontext,autocast=lambda *a,**k:nullcontext(),bfloat16='mock'),
        processor=Processor(),_decode=lambda output,shape:[])
    s.detect_scene(SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8)),'board')
    assert prompts==['wooden cutting board','table']


def test_thin_measured_support_band_is_optional_semantic_rejection():
    from femto_dev.stage2_targets import finite_surface
    points=np.array([[0,y,z] for y in np.linspace(-.2,.2,12) for z in [.82,.85]])
    settings=dict(board_edge_below_target_m=.22,minimum_edge_extent_m=.12,edge_extent_tolerance_m=.03,target_outside_support_tolerance_m=.05)
    fitted=(np.array([0,0,.835]),np.array([-1.,0]),1.)
    docking=dict(max_target_surface_xy_m=.5,plane_tolerance_m=.02)
    center=np.array([.05,0,.86]);pose=np.array([-1.,0,0])
    assert finite_surface(points,center,pose,'board',docking,settings,fitted) is not None
    settings['support_surface_experiment']=dict(enabled=True,minimum_vertical_span_m=.06)
    assert finite_surface(points,center,pose,'board',docking,settings,fitted) is None
    tall=np.array([[0,y,z] for y in np.linspace(-.2,.2,12) for z in [.67,.85]])
    assert finite_surface(tall,center,pose,'board',docking,settings,fitted) is not None


def test_measured_occupied_face_can_release_without_switching_object():
    from types import SimpleNamespace
    from femto_dev.stage2_targets import FiniteSurfaceTracker
    t=FiniteSurfaceTracker.__new__(FiniteSurfaceTracker);t.category='board'
    t.config=dict(robot=dict(footprint_xy_m=[-.3,-.2,.3,.2],collision_boxes_base=[dict(center=[0,0,.1],size=[.6,.4,.2])]),development=dict(
        station_standoff_from_measured_surface_m=dict(board=.12),stage2_navigation=dict(
            target_identity=dict(retain_confirmed_identity=True),docking=dict(target_memory_s=60),
            support_surface_experiment=dict(enabled=True,defer_occupied_surface_anchor=True))))
    t.fix=dict(center=np.array([0.,0.,.86]),surface=np.array([0.,0.,.8]),normal=np.array([-1.,0.]),time_s=0)
    t.complete_anchor=True;t.observations=[(0,0),(1,.5),(2,1.)]
    t.endpoint_obstacle_count=lambda q:3 if abs(q[2])<.1 else 0
    option=dict(center=np.array([.05,0.,.86]),surface=np.array([0.,0.,.8]),normal=np.array([0.,-1.]),score=.8,quality=.8)
    other=dict(option,center=np.array([2.,0.,.86]),score=.99)
    selected=t._select_surface_option([option,other],SimpleNamespace(time_s=1.1))
    assert selected is option and not t.complete_anchor and t.observations==[]


def test_initial_face_quality_does_not_expire_an_established_partial_view():
    from femto_dev.stage2_targets import finite_surface,support_fit_settings
    points=np.array([[0,y,z] for y in np.linspace(-.2,.2,12) for z in [.80,.85]])
    settings=dict(board_edge_below_target_m=.22,minimum_edge_extent_m=.12,edge_extent_tolerance_m=.03,
        target_outside_support_tolerance_m=.05,support_surface_experiment=dict(enabled=True,minimum_vertical_span_m=.06,initial_anchor_only=True))
    fitted=(np.array([0,0,.825]),np.array([-1.,0]),1.)
    docking=dict(max_target_surface_xy_m=.5,plane_tolerance_m=.02);center=np.array([.05,0,.86]);pose=np.array([-1.,0,0])
    assert finite_surface(points,center,pose,'board',docking,support_fit_settings(settings,False),fitted) is None
    assert finite_surface(points,center,pose,'board',docking,support_fit_settings(settings,True),fitted) is not None
    assert settings['support_surface_experiment']['minimum_vertical_span_m']==.06

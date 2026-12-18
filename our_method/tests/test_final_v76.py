"""The selected default must instantiate the tested final navigation method."""
from pathlib import Path
import copy

from rgbnav.contracts import load_config
from rgbnav.continuous_policy import ContinuousPolicy
from rgbnav.lidar_map import LidarMap
from rgbnav.laser_bearing_targets import LaserBearingLandmark
from rgbnav.practical_navigator import PracticalNavigator


def test_selected_default_is_v8final_from_v15_three_stage():
    root=Path(__file__).parents[1]
    default=load_config();canonical=load_config(root/'config/method_r16_final.json')
    assert default==load_config(root/'config/method_v8final.json')
    origin=load_config(root/'config/method_r16_startup_escape.json')
    assert default['method_revision']=='v8final'
    assert origin['method_revision']=='v7.6-r16-targeted-startup-observations-v15'
    assert {key for key in default if default[key]!=origin.get(key)}=={'method_revision'}
    assert {key for key in default if default[key]!=canonical.get(key)} == {
        'method_revision', 'startup_active_observation'}
    assert default['startup_active_observation']['enabled']
    validated=load_config(root/'config/method_v76_three_stage_r16.json')
    validated['lidar']['rtx_probe']=canonical['lidar']['rtx_probe']
    assert canonical==validated
    assert (root/canonical['lidar']['rtx_probe']).is_dir()
    current=copy.deepcopy(default);current['curvature']['async_target_updates']=False
    policy=ContinuousPolicy(current,None,None,None)
    assert isinstance(policy.navigator,PracticalNavigator)
    assert isinstance(policy.grid,LidarMap) and isinstance(policy.target,LaserBearingLandmark)
    assert policy.navigator.startup_survey.stage=='seek_viewpoint'
    assert policy.navigator.startup_survey.egress['rotation_unknown_padding']
    assert policy.navigator.startup_survey.observation.enabled
    assert not policy.navigator.startup_survey.reverse.enabled

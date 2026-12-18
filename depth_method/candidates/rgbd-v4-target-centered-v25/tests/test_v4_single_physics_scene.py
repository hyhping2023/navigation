import pytest
from rgbd_v4.scene_owner import scene_plan

PRIMARY='/World/PhysicsScene'
EXTRA='/World/Workstations/MiniFridge/Asset/physicsScene'
def scene(path,gravity=None,children=None):
    return dict(path=path,gravity=gravity or [0,0,-9.81],children=children or [])

def test_equal_gravity_imported_scene_has_one_explicit_owner():
    assert scene_plan([scene(EXTRA),scene(PRIMARY)],[[],[EXTRA],[PRIMARY]])==[EXTRA]
    assert scene_plan([scene(PRIMARY)],[[],[PRIMARY]])==[]

def test_scene_with_nested_geometry_cannot_disappear():
    with pytest.raises(ValueError,match='children'):
        scene_plan([scene(PRIMARY),scene(EXTRA,children=[EXTRA+'/body'])],[])

def test_incompatible_gravity_is_not_silently_changed():
    with pytest.raises(ValueError,match='Conflicting'):
        scene_plan([scene(PRIMARY),scene(EXTRA,gravity=[0,0,-1.])],[])

def test_missing_primary_or_foreign_owner_rejects():
    with pytest.raises(ValueError,match='primary'):
        scene_plan([scene(EXTRA)],[])
    with pytest.raises(ValueError,match='Foreign'):
        scene_plan([scene(PRIMARY)],[["/another_scene"]])

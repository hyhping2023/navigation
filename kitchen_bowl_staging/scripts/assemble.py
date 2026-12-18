"""Author scene assembly from the layout, original room frame and verified L1 home."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT / "robot"
HEADER = '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
layout = json.loads((ROOT / "layout.json").read_text())


def pose(xyz, yaw):
    return (f'double3 xformOp:translate = {tuple(xyz)}\n'
            f'float xformOp:rotateZ = {yaw}\n'
            'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]')


def ref(name, path, prim, xyz, yaw):
    return f'def Xform "{name}" (prepend references = @{path}@<{prim}>)\n{{\n{pose(xyz,yaw)}\n}}\n'


def indent(text, num):
    return "\n".join(" " * num + line if line else "" for line in text.splitlines())


items = "".join(ref(name,"../assets/"+file+".usda","/Models/"+model,xyz,yaw)
                for name,file,model,xyz,yaw in layout["instances"])
frame = layout["coordinate_frame"]
rows = [(*frame["ex"],0),(*frame["ey"],0),(0,0,1,0),(*frame["origin_world_m"],1)]
matrix = "(" + ", ".join(str(r) for r in rows) + ")"
dock = layout["robot_dock"]
home = json.loads((ROBOT/"home.json").read_text())
joints = json.loads((ROBOT/"asset.json").read_text())["joints"]
overrides = []
for name,cfg in joints.items():
    linear = cfg["unit"]=="m"
    axis = "linear" if linear else "angular"
    value = .040 if linear else math.degrees(home[name])
    drive = f"float drive:{axis}:physics:targetPosition = {value:.8f}" if cfg["driven"] else ""
    overrides.append(f'''over "{name}" (prepend apiSchemas = ["PhysicsJointStateAPI:{axis}"])
{{
    float state:{axis}:physics:position = {value:.8f}
    float state:{axis}:physics:velocity = 0
    {drive}
}}''')
# The SDK parking joint welds its torso to world. Its anchor must follow the
# kitchen-frame transform, even when an application parses the stage directly.
dx,dy=dock["xy"]
dock_world=tuple(frame["origin_world_m"][i]+dx*frame["ex"][i]+dy*frame["ey"][i] for i in (0,1))
heading=math.atan2(frame["ex"][1],frame["ex"][0])+math.radians(dock["yaw_deg"])
half=heading/2
robot_layer = f'''#usda 1.0
(
    defaultPrim = "Mount"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Mount"
{{
    def Xform "L1" (prepend references = @../robot/l1_bimanual.usda@)
    {{
        over "SDKModel"
        {{
            over "Physics"
            {{
                over "parked_base"
                {{
                    point3f physics:localPos0 = ({dock_world[0]},{dock_world[1]},0.2523875922)
                    quatf physics:localRot0 = ({math.cos(half)},0,0,{math.sin(half)})
                }}
{indent(chr(10).join(overrides),16)}
            }}
        }}
    }}
}}
'''
(ROOT/"scene/robot_mount.usda").write_text(robot_layer)
tables = "".join(ref(n,"../assets/table_current.usda","/Table",p,y) for n,p,y in
                 [("TableA",[1.42,.75,0],180),("TableB",[.87,2.0,0],270)])
mount = ref("RobotDock","robot_mount.usda","/Mount",[*dock["xy"],0],dock["yaw_deg"])
board_x, board_y, board_z = layout["cutting_board_origin"]
# The retained workstation parent is translated and turned 180 degrees.
board_local = (3.17-board_x, 6.25-board_y, board_z)
stage = HEADER + f'''    subLayers = [@room.usda@]
)
def Xform "World"
{{
    over "PhysicsScene" {{
        uint physxScene:timeStepsPerSecond = 120
        bool physxScene:enableGPUDynamics = false
    }}
    def DomeLight "Fill" {{
        float inputs:intensity = 420
    }}
    def Xform "KitchenFrame"
    {{
        matrix4d xformOp:transform = {matrix}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        def Xform "RetainedFixtures" (prepend references = @fixtures.usda@</World>)
        {{
{indent(pose([3.17,6.25,0],180),12)}
            over "Workstations"
            {{
                over "TableA" (active = false) {{}}
                over "TableB" (active = false) {{}}
                over "MiniFridge" (active = false) {{}}
                over "CuttingBoard" {{
                    double3 xformOp:translate = {board_local}
                }}
            }}
        }}
        def Xform "Tables"
        {{
{indent(tables,12)}
        }}
        def Xform "Items"
        {{
{indent(items,12)}
        }}
{indent(mount,8)}
    }}
}}
'''
(ROOT/"scene/kitchen.usda").write_text(stage)

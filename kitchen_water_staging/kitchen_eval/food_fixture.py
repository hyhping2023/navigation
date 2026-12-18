"""Validate cutting on the composed kitchen's board with a kinematic dicer fixture.

Usage from the benchmark: python -m kitchen_eval.food_fixture --gpu 3 --out validation/food_fixture.json
Setup movements and applied knob torque in this fixture are private instrument inputs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from .cooking import ITEMS, KNOB
from .food_physics import BOARD, DICER, FoodPhysics, IDX, split_names
from .catalog import ROOT


def run():
    import omni.usd
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils

    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(ROOT/"scene/kitchen.usda"))
    stage=ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    cfg=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene"))
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateBroadphaseTypeAttr("MBP")
    cfg.CreateTimeStepsPerSecondAttr(120)
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(DICER)).CreateKinematicEnabledAttr(True)
    food=FoodPhysics(stage)
    iface=get_physx_simulation_interface()
    sid=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    support={}
    serving_loads={}
    blade_hits={}
    label=""
    def report(headers, data):
        for h in headers:
            key=tuple(sorted((h.collider0,h.collider1)))
            if h.type.name=="CONTACT_LOST":
                support.pop(key,None)
                serving_loads.pop(key,None)
                continue
            paths=[str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.collider0,h.collider1)]
            names=[str(PhysicsSchemaTools.intToSdfPath(a)).split("/")[-1] for a in (h.actor0,h.actor1)]
            pts=data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
            serving_loads.pop(key,None)
            for j in (0,1):
                if names[j] not in food.profiles: continue
                if paths[1-j].startswith(DICER+"/Blade") and any(np.linalg.norm(p.impulse)>1e-9 for p in pts):
                    blade_hits.setdefault(label,set()).add(paths[1-j].split("/")[-1])
                if (names[1-j] in ("BowlLarge","BowlSmall") or names[1-j] in food.profiles) and any(
                        np.linalg.norm(p.impulse)>1e-9 and p.normal[2]*(1 if j==0 else -1)>.35 for p in pts):
                    serving_loads[key]=(names[j],names[1-j])
            side=next((j for j in (0,1) if paths[1-j].startswith(BOARD+"/") and names[j] in food.profiles),None)
            if side is None: continue
            load=any(np.linalg.norm(p.impulse)>1e-9 and p.normal[2]*(1 if side==0 else -1)>.4
                     for p in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data])
            if load: support[key]=names[side]
            else: support.pop(key,None)
    sub=iface.subscribe_contact_report_events(report)
    dt=1/120
    iface.attach_stage(sid)
    iface.simulate(dt,0)
    iface.fetch_results()
    sim=tensors.create_simulation_view("numpy",stage_id=sid)
    assert sim.device_ordinal==-1
    food.bind(sim)
    dicer=food.views["Dicer"]
    initial=dicer.get_transforms()[0].copy()
    board=np.asarray(initial[:3],dtype=float)
    board[2]=.777
    q=initial[3:].copy()
    tick=0
    events=[]
    snap=None
    def step():
        nonlocal tick,snap
        tick+=1
        iface.simulate(dt,tick*dt)
        iface.fetch_results()
        snap=food.step(dt)
        events.extend(snap["events"])
    def wait(n):
        for _ in range(n): step()
    def tool(xyz,n):
        p=dicer.get_transforms()[0,:3].copy()
        for j in range(1,n+1):
            pos=p+(np.array(xyz)-p)*(j/n)
            dicer.set_kinematic_targets(np.array([np.r_[pos,q]],dtype='f'),IDX)
            step()
    def place(name,xyz,rot=(0.,0.,0.,1.)):
        v=food.views[name]
        v.set_transforms(np.array([np.r_[xyz,rot]],dtype='f'),IDX)
        v.set_velocities(np.zeros((1,6),dtype='f'),IDX)
        v.wake_up(IDX)
    checks={}
    pieces={}
    traces={}
    try:
        tool(board+[0,0,.16],100)
        wait(45)
        checks["whole_only_reset"]=set(snap["active_foods"])==set(food.sources)
        # A full press onto an apple supported by the adjacent tabletop cannot split it.
        label="off_board"
        off=board+np.array([0,-.34,-.027])
        place("Apple",off+[0,0,.002])
        tool(off+[0,0,.13],75)
        tool(off+[0,0,.007],120)
        tool(off+[0,0,.14],80)
        checks["off_board_no_split"]=not events and bool(blade_hits.get(label))
        tool(board+[0,0,.14],70)
        for fruit in ("Apple","Pear","TomatoLeft"):
            place(fruit,board+[0,0,.002])
            wait(90)
            center=food.views[fruit].get_transforms()[0,:3].copy()
            h=np.ptp(food.hulls[fruit][:,2])
            tool(center+[0,0,h+.023],70)
            if fruit=="Apple":
                label="shallow"
                tool(center+[0,0,h-.003],55)
                tool(center+[0,0,h+.030],50)
                checks["touch_retract_no_split"]=not events and fruit in snap["active_foods"] and bool(blade_hits.get(label))
                label="off_center"
                tool(center+[.038,0,h+.020],40)
                tool(center+[.038,0,.012],80)
                tool(center+[.038,0,h+.05],70)
                checks["off_center_no_split"]=not events and bool(blade_hits.get(label))
                place(fruit,board+[0,0,.002])
                wait(60)
                center=food.views[fruit].get_transforms()[0,:3].copy()
                tool(center+[0,0,h+.034],70)
            label="press_"+fruit
            tool(center+[0,0,.003],145)
            attempt=food.attempts.get(fruit)
            traces[fruit]=dict(attempt=attempt,board_loads=sorted(set(support.values())),
                               whole_pose=food.views[fruit].get_transforms()[0].tolist(),
                               final_tool_pose=dicer.get_transforms()[0].tolist())
            print(fruit,events[-1:] if fruit in snap["cuts"] else traces[fruit],flush=True)
            tool(center+[0,0,.16],105)
            wait(105)
            children=split_names(fruit)
            checks[fruit+"_six"]=snap["cuts"].get(fruit)==children
            checks[fruit+"_board"]=set(children)<=set(support.values())
            if fruit not in snap["cuts"]:
                continue
            pieces[fruit]=dict(parent_excluded=fruit not in snap["active_foods"],
                    body_count=sum(food.views[n].count for n in children),
                    max_speed=max(float(np.linalg.norm(food.views[n].get_velocities()[0,:3])) for n in children),
                    source_mass_kg=stage.GetPrimAtPath(ITEMS+"/"+fruit).GetAttribute("physics:mass").Get(),
                    mass_sum_kg=sum(float(np.ravel(food.views[n].get_masses())[0]) for n in children),
                    poses={n:food.views[n].get_transforms()[0].tolist() for n in children})
            checks[fruit+"_stable"]=pieces[fruit]["max_speed"]<.015
            checks[fruit+"_mass"]=abs(pieces[fruit]["mass_sum_kg"]-pieces[fruit]["source_mass_kg"])<1e-6
            tool(center+[0,0,.008],95)
            tool(center+[0,0,.16],85)
            checks[fruit+"_idempotent"]=sum(r["parent"]==fruit for r in events)==1
            if fruit=="Apple":
                before={n:food.views[n].get_transforms()[0,:3].copy() for n in children}
                child=children[0]
                radial=before[child]-np.mean(list(before.values()),axis=0)
                radial[2]=0
                force=np.asarray([.34*radial/np.linalg.norm(radial)],dtype="f")
                for _ in range(16):
                    food.views[child].apply_forces_and_torques_at_position(force,None,None,IDX,True)
                    step()
                wait(30)
                shifts={n:float(np.linalg.norm(food.views[n].get_transforms()[0,:3]-pos)) for n,pos in before.items()}
                traces["single_wedge_force_shift_m"]=shifts
                checks["independent_motion"]=shifts[child]>.012 and max(shifts[n] for n in children[1:])<.012
            for i,n in enumerate(children):
                place(n,board+[.37+(i%3)*.08,-.23+(i//3)*.09,.12])
            wait(28)
        # Place the six real apple bodies in the two real bowls, first 4:2,
        # then transfer one to measure 3:3. Count load paths and cavity membership.
        bowls={n:sim.create_rigid_body_view(ITEMS+"/"+n) for n in ("BowlLarge","BowlSmall")}
        frame=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/KitchenFrame"))
        for (name,view),x in zip(bowls.items(),(1.31,1.69)):
            xyz=np.array(frame.Transform(Gf.Vec3d(x,.51,.753)))
            view.set_transforms(np.array([np.r_[xyz,0,0,0,1]],dtype='f'),IDX)
            view.set_velocities(np.zeros((1,6),dtype='f'),IDX)
            view.wake_up(IDX)
        def portion(name):
            pos=bowls[name].get_transforms()[0,:3]
            allowed={n for n in split_names("Apple") if
                     np.linalg.norm(food.views[n].get_transforms()[0,:2]-pos[:2])<.06 and
                     .001<food.views[n].get_transforms()[0,2]-pos[2]<.078}
            seated=set()
            while True:
                linked={n for n,b in serving_loads.values() if n in allowed and (b==name or b in seated)}
                if not linked-seated: return sorted(seated)
                seated|=linked
        wait(60)
        if "Apple" in food.cuts:
            names=split_names("Apple")
            for n,dish,i in [(n,"BowlLarge" if j<4 else "BowlSmall",j if j<4 else j-4) for j,n in enumerate(names)]:
                pos=bowls[dish].get_transforms()[0,:3]
                place(n,pos+[.025*math.cos(i*math.pi/2),.025*math.sin(i*math.pi/2),.053])
                wait(38)
            wait(100)
            before={n:portion(n) for n in bowls}
            place(names[3],bowls["BowlSmall"].get_transforms()[0,:3]+[-.020,-.015,.058])
            wait(150)
            after={n:portion(n) for n in bowls}
            traces["portion_counts"]={"before":before,"after_correction":after}
            checks["four_two_portion"]=set(before["BowlLarge"])==set(names[:4]) and set(before["BowlSmall"])==set(names[4:])
            checks["three_three_recovery"]=set(after["BowlLarge"])==set(names[:3]) and set(after["BowlSmall"])==set(names[3:])
        # Stage two different source wedges on the physical pot floor.
        heated=["AppleW1","TomatoLeftW1"]
        if all(n in food.active for n in heated):
            pot=food.cooking.views["Pot"].get_transforms()[0,:3]
            for name,dx in zip(heated,[-.032,.032]):
                place(name,pot+[dx,0,.029])
            wait(100)
            dial=food.cooking.views["StoveKnob"]
            for _ in range(100):
                dial.apply_forces_and_torques_at_position(None,np.array([[0,.00010,0]],dtype='f'),None,IDX,False)
                step()
                if snap["thermal"]["stove_on"]: break
            wait(790)
            traces["cook"]=snap["thermal"]
            checks["two_species_soft"]=all(snap["thermal"]["items"][n]["state"]=="soft" for n in heated)
            checks["siblings_raw"]=all(row["dose_s"]==0 for n,row in snap["thermal"]["items"].items() if n not in heated)
            # Heat the other intact tomato before cutting. Its six new rigid
            # children must each inherit identical history, without cooking on the board.
            warm_parent="TomatoRight"
            place(warm_parent,pot+[0,.027,.036])
            wait(230)
            place(warm_parent,board+[0,0,.002])
            wait(100)
            prior=snap["thermal"]["items"][warm_parent].copy()
            fruit_pos=food.views[warm_parent].get_transforms()[0,:3].copy()
            tool(fruit_pos+[0,0,.090],75)
            label="press_preheated_tomato"
            tool(fruit_pos+[0,0,.003],120)
            tool(fruit_pos+[0,0,.150],100)
            wait(60)
            children=split_names(warm_parent)
            inherited={n:snap["thermal"]["items"].get(n) for n in children}
            checks["heated_parent_split"]=food.cuts.get(warm_parent)==children and prior["state"]=="warming"
            checks["all_wedges_inherit"]=all(row and row["state"]==prior["state"] and
                                             row["dose_s"]==prior["dose_s"] and not row["heating"]
                                             for row in inherited.values())
            traces["inherited_heat"]={"parent_before_press":prior,"pieces_after_press":inherited}
        else:
            checks["two_species_soft"]=False
        traces["blade_contacts_by_trial"]={k:sorted(v) for k,v in blade_hits.items() if k}
        return dict(passed=all(checks.values()),fixture_only=True,stage="scene/kitchen.usda",physics="CPU PhysX",
                    hz=120,checks=checks,events=events,pieces=pieces,diagnostics=traces,
                    procedure="Original full kitchen, original board and fruit. A kinematic fixture moves the original dicer. Food placements and knob torque are privileged setup.",
                    sha256={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in [
                    "kitchen_eval/food_physics.py","kitchen_eval/food_fixture.py","kitchen_eval/cooking.py",
                    "assets/dicer.usda","assets/produce.usda","assets/cookware.usda","scene/fixtures.usda","scene/kitchen.usda"]})
    finally:
        sub=None
        food.close()
        iface.detach_stage()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    gpu=subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":a.gpu,"physics_gpu":0,"multi_gpu":False,"disable_viewport_updates":True,
                       "extra_args":["--/physics/updateToUsd=false","--enable","omni.physx.tensors"]},
                      experience="/home/ubuntu/IsaacLab/apps/isaaclab.python.headless.kit")
    try:
        result=run()
        a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(result["checks"],flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()
    if not result["passed"]: raise SystemExit(1)

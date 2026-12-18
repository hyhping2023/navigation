"""Run the three production observers on one idle mobile L1, using the full CPU kitchen sampler."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kitchen_eval.catalog import load_catalog
from kitchen_eval.food_physics import FoodPhysics
from kitchen_eval.runner import DT, save
from kitchen_eval.scoring import evaluate
from kitchen_eval.seasoning import CUBES, SeasoningStation
from kitchen_eval.suite_evidence import SuiteObserver
from kitchen_eval.suite_plant import ContactSampler, MobileBase, TORSO
from kitchen_eval.suite_sim import StateSampler, install_sink_liner

TASKS = {"D1":(7,("salt_lift","salt_pour","salt_return")),
         "D3":(11,("jar_open","sugar_pick","sugar_pot","jar_closed")),
         "D4":(9,("salt_lift","salt_pour","salt_return"))}


def summary(facts):
    return {k:facts[k] for k in ("base_pose","angle_deg","support","active_foods","contents","seasoning","thermal")}


def run(cfg,su):
    import carb
    import omni.physics.tensors as tensors
    import omni.usd

    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(ROOT/"scene/kitchen.usda")):
        raise RuntimeError("Could not load the canonical scene")
    stage=ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
    base=MobileBase(stage)
    sink=install_sink_liner(stage)
    station=SeasoningStation.from_stage(stage)
    food=FoodPhysics(stage,cutting=True,cooking=True)
    catalog=load_catalog()
    observers={code:SuiteObserver(code) for code in TASKS}
    frames={code:[] for code in TASKS}
    try:
        sim=su.SimulationContext(cfg)
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
        stage_id=int(ctx.get_stage_id())
        contact=ContactSampler(stage,stage_id)
        sim.reset()
        sv=tensors.create_simulation_view("numpy",stage_id=stage_id)
        if sv.device_ordinal!=-1:
            raise RuntimeError("Expected CPU PhysX")
        art=sv.create_articulation_view(TORSO)
        assert art.count==1
        food.bind(sv)
        sampler=StateSampler(sv,base,contact,food,sink,station)
        names=list(art.shared_metatype.dof_names)
        home=json.loads((ROOT/"robot/home.json").read_text())
        target=np.array([[home.get(n,.040) for n in names]],dtype=np.float32)
        idx=np.array([0],dtype=np.uint32)
        art.set_dof_positions(target.copy(),idx)
        art.set_dof_velocities(np.zeros_like(target),idx)
        def tick(t):
            art.set_dof_position_targets(target,idx)
            sim.step(render=False)
            facts=sampler.read(DT,art)
            for code,observer in observers.items():
                values=observer.sample(t,facts)
                if t>=0: frames[code].append(dict(t=t,values=values))
            return facts
        for step in range(120):
            facts=tick((step-119)*DT)
        reset=summary(facts)
        layout=json.loads((ROOT/"layout.json").read_text())
        nominal=layout["robot_dock"]
        needed={("Apple","TableB"),("Pear","TableB"),("TomatoLeft","Shelf"),("TomatoRight","Shelf"),
                ("BowlSmall","BowlLarge"),("BowlLarge","WashBasin"),("SeasoningTray","TableB"),
                ("SaltShaker","SeasoningTray"),("SugarJar","SeasoningTray"),("SugarLid","SugarJar"),
                *((n,"SugarJar") for n in CUBES)}
        elapsed=0
        for count in (24,120):  # 0.2 s fixed action followed by the default 1 s settle
            base.command([0.,0.,0.],facts["base_pose"][2])
            for _ in range(count):
                elapsed+=1
                facts=tick(elapsed*DT)
        end=summary(facts)
        results={}
        checks={"canonical_mobile_dock":np.linalg.norm(np.array(reset["base_pose"][:2])-nominal["xy"])<.012
                    and abs(reset["base_pose"][2]-math.radians(nominal["yaw_deg"]))<.020,
                "closed_fridge_and_support_chain":abs(reset["angle_deg"])<3 and needed<=set(map(tuple,reset["support"])),
                "intact_foods_and_thermal_sampler":set(reset["active_foods"])=={"Apple","Pear","TomatoLeft","TomatoRight"}
                    and isinstance(reset["thermal"]["stove_on"],bool) and not reset["thermal"]["stove_on"],
                "station_remains_stocked":end["seasoning"]["salt_in_tray"] and end["seasoning"]["lid_seated"]
                    and set(end["seasoning"]["jar_ids"])==set(CUBES) and end["seasoning"]["pot_g"]==0
                    and end["seasoning"]["spilled_g"]==0}
        for code,(expected,keys) in TASKS.items():
            scored=evaluate(catalog[code],dict(task=code,frames=frames[code],ended=True))
            final=scored["final"]
            unknown=sorted({k for f in scored["timeline"] for k,v in f["states"].items() if v is None})
            checks[code+"_complete_criteria"]=final["total"]==expected and not unknown and final["ended"]
            checks[code+"_no_seasoning_credit"]=all(f["states"][k] is False for f in scored["timeline"] for k in keys)
            results[code]=dict(final=final,criteria_unknown_anywhere=unknown,seasoning_criteria=keys,
                               scored_frames=len(frames[code]),first_values=frames[code][0]["values"])
        files=("validation/seasoning_sampler_smoke.py","scene/kitchen.usda","assets/seasonings.usda",
               "kitchen_eval/suite_sim.py","kitchen_eval/suite_plant.py","kitchen_eval/food_physics.py",
               "kitchen_eval/cooking.py","kitchen_eval/suite_sink.py","kitchen_eval/seasoning.py",
               "kitchen_eval/suite_evidence.py","kitchen_eval/scoring.py","kitchen_eval/criteria.json","TASK_SCENARIOS.md")
        return dict(completed=True,passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
                    physics_device_ordinal=sv.device_ordinal,dt=DT,reset_steps=120,hold_steps=24,
                    settle_steps=120,model_calls=0,rendered_frames=0,
                    method="Three independent SuiteObserver instances consume the same StateSampler output "
                           "on every real physics tick; no task success, controls from a policy, or RGB injected.",
                    reset=reset,settled=end,tasks=results,sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    finally:
        food.close()


if __name__=="__main__":
    from isaaclab.app import add_launcher_args, launch_simulation
    import isaaclab.sim as su
    from isaaclab_physx.physics import PhysxCfg
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    add_launcher_args(parser)
    args=parser.parse_args()
    args.headless=True
    args.enable_cameras=False
    cfg=su.SimulationCfg(dt=DT,device="cpu",physics=PhysxCfg(solver_type=1),
                         physics_prim_path="/World/SuitePhysics",render_interval=1000000)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save(args.output,dict(completed=False,passed=False))
    with launch_simulation(cfg,args):
        try:
            result=run(cfg,su)
            save(args.output,result)
            print("SAMPLER SMOKE",result["checks"],flush=True)
        except BaseException:
            error=traceback.format_exc()
            save(args.output,dict(completed=False,passed=False,error=error))
            print(error,file=sys.stderr,flush=True)
            sys.stdout.flush();os._exit(1)
        if not result["passed"]:
            sys.stdout.flush();sys.stderr.flush();os._exit(1)

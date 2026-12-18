"""ApexNav policy: RGB -> predicted geometry/perception -> original planner -> token."""

from __future__ import annotations
import time
import hashlib
import json
import numpy as np
from .contracts import Action, Observation
from .actions import TokenController


class NavigationPolicy:
    def __init__(self, config: dict, geometry, perception, planner):
        self.config, self.geometry, self.perception, self.planner = config, geometry, perception, planner
        self.controller = TokenController(config["execution"])
        self.category = None

    def reset(self, category: str):
        if category not in self.config["categories"]:
            raise ValueError("Unknown goal category")
        self.category = category
        self.geometry.reset(); self.planner.reset(); self.controller.reset()
        self.last_time = -1.
        self.last_perception = -float("inf")
        self.last_plan = -float("inf")
        self.last_tracked = 0.
        self.detections, self.itm_score, self.plan = [], 0., None
        self.perception_sequence = 0
        self.terminal = False
        self.geometry_source=None
        return {"category":category,"observation_keys":["rgb","time_s","previous_action"],
            "config_sha256":hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest(),
            "action_contract":"differential_six_v1","geometry_source":self.config["geometry"]["backend"],
            "oracle_used_for_control":False}

    def step(self, observation: Observation) -> dict:
        if self.category is None:
            raise RuntimeError("Reset policy before stepping")
        if observation.time_s <= self.last_time:
            raise ValueError("Policy requires strictly increasing timestamps")
        self.last_time = observation.time_s
        if self.terminal:
            return {"action_id":int(Action.ARRIVE),"action":"ARRIVE","reason":"arrival_latched","terminal":True}
        started = time.monotonic()
        geometry = self.geometry.step(observation)
        self.controller.last_action = observation.previous_action
        if geometry.tracked and self.geometry_source!=geometry.source:
            self.planner.reset();self.controller.reset();self.plan=None
            self.last_plan=-float("inf");self.last_perception=-float("inf")
            self.geometry_source=geometry.source
        if geometry.tracked:
            self.last_tracked = observation.time_s
        updated_perception = False
        recovery = self.controller.pop_recovery_request() if geometry.tracked else None
        if geometry.tracked and (recovery or observation.time_s-self.last_perception >= self.config["perception"]["period_s"]-1e-8):
            self.detections,self.itm_score = self.perception.step(observation.rgb,self.category)
            self.last_perception = observation.time_s
            self.perception_sequence += 1
            updated_perception = True
        if geometry.tracked and (recovery or ((updated_perception or self.plan is None) and observation.time_s-self.last_plan >= self.config["planner"]["period_s"]-1e-8)):
            options={"recovery":recovery} if recovery else {}
            self.plan = self.planner.step(geometry,self.detections,self.itm_score,self.category,**options)
            self.last_plan = observation.time_s
        visible = (observation.time_s-self.last_perception <= self.config["perception"]["period_s"]+1e-8 and
                   any(d.label_index == 0 and int(d.mask.sum()) >= self.config["execution"]["arrival_min_mask_pixels_640"] for d in self.detections))
        action,reason = self.controller.decide(self.plan,geometry,observation.time_s,visible,self.perception_sequence)
        self.terminal = action == Action.ARRIVE
        failure = None
        if observation.time_s-self.last_tracked > self.config["geometry"]["max_lost_seconds"]:
            failure = "tracking_lost"
        if observation.time_s >= self.config["execution"]["max_episode_seconds"]:
            failure = "timeout"
        return {"action_id":int(action),"action":action.name,"reason":reason,"terminal":self.terminal,
            "failure":failure,"tracked":geometry.tracked,"tracking_inliers":geometry.inliers,
            "geometry_source":geometry.source,
            "predicted_base_xy":geometry.map_from_base[:2,3].tolist(),
            "predicted_base_yaw":float(np.arctan2(geometry.map_from_base[1,0],geometry.map_from_base[0,0])),
            "target_visible_prediction":visible,"detections":len(self.detections),"itm_cosine":self.itm_score,
            "plan_mode":None if self.plan is None else self.plan.mode,
            "path_complete":False if self.plan is None else self.plan.path_complete,
            "path_xy":[] if self.plan is None else self.plan.path_xy.tolist(),
            "controller_state":self.controller.diagnostics(),
            "planner_state":None if self.plan is None else self.plan.diagnostics,
            "latency_wall_s":time.monotonic()-started,"oracle_used_for_control":False}

"""Sensor-independent regression of the final motor-write gate contract."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.control.motion_gate import LatchedMotionGate, MotionLease


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=False)
    checks={}
    lease=MotionLease("request_1","anchor_1",1.,2.,True,True,-.03,0.,.3)
    def call(gate=None,now=1.,anchor="anchor_1",tracking=True,proof=lease,v=-.03,w=0.,request="request_1"):
        return (gate or LatchedMotionGate()).filter(request,v,w,now,anchor_id=anchor,tracking_valid=tracking,lease=proof)
    checks["validated_signed_reverse_allowed"]=call()[:2]==(-.03,0.)
    checks["invalid_tracking_zeroes_command"]=call(tracking=False)[:2]==(0.,0.)
    checks["missing_lease_zeroes_command"]=call(proof=None)[:2]==(0.,0.)
    checks["wrong_epoch_zeroes_command"]=call(anchor="other")[2]["reason"]=="lease_anchor_mismatch"
    checks["wrong_request_zeroes_command"]=call(request="other")[2]["reason"]=="lease_request_mismatch"
    checks["expired_lease_zeroes_command"]=call(now=2.)[2]["reason"]=="motion_lease_expired_or_noncausal"
    checks["stop_horizon_checked_before_expiry"]=call(now=1.8)[2]["reason"]=="lease_does_not_cover_stop"
    checks["unproven_volume_zeroes_command"]=call(proof=replace(lease,geometry_supported=False))[2]["reason"]=="complete_body_volume_unproven"
    checks["uncalibrated_volume_cannot_authorize"]=call(proof=replace(lease,budgets_validated=False))[2]["reason"]=="uncalibrated_evidence_budgets"
    checks["opposite_sign_cannot_reuse_lease"]=call(v=.03)[2]["reason"]=="lease_motion_mismatch"
    checks["turn_cannot_reuse_translation_lease"]=call(w=.1)[2]["reason"]=="lease_motion_mismatch"
    gate=LatchedMotionGate()
    call(gate,tracking=False)
    checks["fault_clear_does_not_resume_old_request"]=call(gate,now=1.1)[2]["reason"]=="latched_tracking_invalid"
    checks["new_request_requires_new_bound_lease"]=call(gate,now=1.2,request="request_2",proof=replace(lease,request_id="request_2"))[2]["allowed"]
    diagnostic=replace(lease,kind="privileged_fixed_setup_diagnostic",budgets_validated=False)
    checks["diagnostic_lease_forbidden_by_default"]=call(proof=diagnostic)[2]["reason"]=="diagnostic_lease_forbidden"
    checks["diagnostic_requires_explicit_constructor"]=call(LatchedMotionGate(allow_fixed_setup_diagnostic=True),proof=diagnostic)[2]["allowed"]
    gate=LatchedMotionGate();call(gate,now=1.2)
    try:call(gate,now=1.1);checks["noncausal_gate_clock_rejected"]=False
    except ValueError:checks["noncausal_gate_clock_rejected"]=True
    result={"scope":"offline contract checks; no motors or geometry oracle", "checks":checks,"all_checks_passed":all(checks.values())}
    (a.output_dir/"motion_gate.json").write_text(json.dumps(result,indent=2)+"\n")
    for f in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/control/motion_gate.py"]:shutil.copy2(f,a.output_dir/f.name)
    print(json.dumps(result,indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())

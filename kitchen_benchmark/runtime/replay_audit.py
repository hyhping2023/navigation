"""Independently replay a recorded score and audit the policy I/O boundary."""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scoring.manifest_adapter import score_manifest

EXPECTED=frozenset(("instruction","tick","joint_order","q","rgb_jpeg","depth_registered_mm_png",
                    "K_rgb","rgb_optical_to_base","joint_limits"))


def audit(folder):
    root=folder/"private"
    manifest=json.loads((root/"manifest.json").read_text())
    receipt=json.loads((folder/"receipt.json").read_text())
    calibration=root/"scorer-calibration.json"
    values=json.loads(calibration.read_text()) if calibration.exists() else {}
    with gzip.open(root/"scorer-trace.json.gz","rt") as trace:
        replay=score_manifest(manifest,json.load(trace),values)
    messages=0
    complete=True
    with gzip.open(root/"policy-io.jsonl.gz","rt") as stream:
        for line in stream:
            obj=json.loads(line)
            obs=obj["observation"]
            complete=complete and set(obs)==EXPECTED and obs["tick"]==12*messages
            complete=complete and len(obs["q"])==len(obs["joint_order"])==len(obs["joint_limits"])==16
            complete=complete and obs["instruction"]==manifest["instruction"]
            complete=complete and bool(obs["rgb_jpeg"]) and bool(obs["depth_registered_mm_png"])
            messages+=1
    return dict(run=folder.name,case=manifest["instance_id"],public_fields=sorted(EXPECTED),
      observed_messages=messages,public_packet_contract=bool(messages and complete),
      replay_equals_live=replay==receipt["score"],score=replay)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folders",nargs="+",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    results=[audit(f) for f in args.folders]
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False))
    for result in results:
        print(result["run"], result["observed_messages"],result["public_packet_contract"],
              result["replay_equals_live"], result["score"]["success"])
    if not all(r["public_packet_contract"] and r["replay_equals_live"] for r in results):
        raise SystemExit(1)

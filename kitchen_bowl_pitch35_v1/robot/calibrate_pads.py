"""Bind the SDK distal finger faces to observed positive and negative physical contacts."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSET = HERE / "l1_bimanual.usda"
ROBOT_SHA = "708d9f0cd8ff841a75649950545248393072fbb02155daa8aca857974fd63973"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(point, patch):
    distances = [abs(a-b) for a,b in zip(point,patch["center"])]
    return all(value <= limit for value,limit in zip(distances,
                [patch["half"][0],patch["tolerance"],patch["half"][1]]))


def main():
    assert digest(ASSET) == ROBOT_SHA
    positives = ["fixture_06", "fixture_left_01"]
    positives += [f"fixture_{side}_{delta}" for side in ["left","right"] for delta in ["-0.006","0.006"]]
    negatives = ["backstop_01"]
    patches = {}
    for side in ["right","left"]:
        for finger,sign in [("right",1),("left",-1)]:
            # The distal planar face lies near |y|=7.7 mm; outer surfaces and
            # the proximal curved transition are excluded in finger-link coordinates.
            patches[f"xarm_{side}_{finger}_finger"] = dict(center=[0, sign*.0077, .074],
                normal=[0,sign,0], u=[1,0,0], half=[.012,.0072], tolerance=.0013)
    receipts = {}
    all_held = True
    for stem in positives:
        path = HERE/"logs"/(stem+".json")
        d = json.loads(path.read_text())
        hold = [r for r in d["trace"] if r["phase"]=="hold"]
        names = list(hold[0]["contact_points_finger_frame"])
        accepted = {n:0 for n in names}
        hits = {n:0 for n in names}
        total = {n:0 for n in names}
        for row in hold:
            for name,points in row["contact_points_finger_frame"].items():
                mask = [inside(p,patches[name]) for p in points]
                accepted[name] += int(any(mask))
                hits[name] += sum(mask)
                total[name] += len(mask)
        valid = d["passed"] and len(hold)==60 and all(x==len(hold) for x in accepted.values())
        all_held &= valid
        receipts[path.name] = dict(sha256=digest(path), fixture_passed=d["passed"], hold_ticks=len(hold),
                                   classified_pad_ticks=accepted, classified_pad_points=hits, recorded_points=total)
    no_false_hits = True
    for stem in negatives:
        path = HERE/"logs"/(stem+".json")
        d = json.loads(path.read_text())
        counts = {n:len(rows) for n,rows in d["hits"].items()}
        wrong = {n:sum(inside(r["point_local_m"],patches[n]) for r in rows) for n,rows in d["hits"].items()}
        no_false_hits &= d["passed"] and set(counts)==set(patches) and min(counts.values())>0 and max(wrong.values())==0
        receipts[path.name] = dict(sha256=digest(path), fixture_passed=d["passed"], backstop_contacts=counts, false_pad_points=wrong)
    result = dict(schema="kitchen-fixture-calibration-v1",robot_layer_sha256=ROBOT_SHA,asset_sha256={},
                  values=dict(pad_patches_verified=all_held and no_false_hits, pad_patches=patches), receipts=receipts,
                  scope="Four SDK distal finger faces. 48 mm diameter upright cylinder on a 120 mm pedestal at centered and ±6 mm lateral offsets, and four 7 mm radius proximal outer-surface backstops.")
    (HERE/"pad_calibration.json").write_text(json.dumps(result,indent=2)+"\n")
    if not result["values"]["pad_patches_verified"]:
        raise ValueError(receipts)
    print("Four fingers accepted the six sustained lifts and rejected all four proximal backstops.")


if __name__ == "__main__":
    main()

"""Post-hoc B1 event targets and diagnostic strata. NEVER feed them to a policy."""
from pathlib import Path
from collections import Counter
import csv
import gzip
import hashlib
import json

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT / "training/data/b1_normal_recovery.npz"
HZ = 5


def split_ids(paths, seeds, digest):
    """Match learn.prepare exactly, including its held-out retry family."""
    retry = np.array(["/recovery_regrasp_" in p for p in paths])
    order = np.random.default_rng(1612).permutation(np.flatnonzero(~retry))
    n = round(0.1 * len(order))
    groups = dict(train=order[2*n:], valid=order[n:2*n], test=order[:n],
                  regrasp=np.flatnonzero(retry))
    names = np.empty(len(paths), dtype="<U7")
    for name, indices in groups.items():
        names[indices] = name
    saved = OUT / "models/transformer_2026/split.json"
    if saved.exists():
        expected = json.loads(saved.read_text())
        assert expected["source_sha256"] == digest
        assert expected["seeds"] == {k: seeds[v].tolist() for k, v in groups.items()}
    return names


def changes(a):
    delta = np.diff(a.astype(np.int8))
    return np.flatnonzero(delta == 1) + 1, np.flatnonzero(delta == -1) + 1


def event_steps(seconds, n):
    # Action k affects (k/5, (k+1)/5]. Ignore post-done settling events.
    k = np.ceil(seconds * HZ - 1e-8).astype(int) - 1
    return k[(k >= 0) & (k < n - 1)]


def describe(rows):
    def median(name):
        return round(float(np.median([r[name] for r in rows])), 5)

    return dict(episodes=len(rows), frames=sum(r["frames"] for r in rows),
                two_close_cycles=sum(r["close_cycles"] == 2 for r in rows),
                first_goal_before_open=sum(bool(r["first_goal_s"] < r["open_s"]) for r in rows),
                sustained_goal_before_open=sum(bool(r["sustained_goal_s"] < r["open_s"]) for r in rows),
                first_goal_after_done=sum(bool(r["first_goal_s"] > r["done_s"]) for r in rows),
                episodes_with_goal_reentry=sum(r["goal_entries"] > 1 for r in rows),
                small_reentries=sum(r["small_entries"] > 1 for r in rows),
                basin_lost=sum(r["basin_losses"] > 0 for r in rows),
                basin_repeated_loss=sum(r["basin_losses"] > 1 for r in rows),
                median_basin_false_s=median("basin_false_s"),
                median_first_goal_minus_open_s=median("first_goal_minus_open_s"))


def main():
    meta = json.loads(SOURCE.with_suffix(".json").read_text())
    paths, seeds = meta["source_paths"], np.asarray(meta["source_seeds"])
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    with np.load(SOURCE, allow_pickle=False) as d:
        off, a = d["episode_offset"], d["actions"]
        ei, clock = d["episode_index"], d["features"][:, 22] * 120
        assert len(paths) == len(set(paths)) == len(set(seeds)) == len(off) - 1
        assert off[0] == 0 and off[-1] == len(a) and np.array_equal(np.diff(off), d["episode_lengths"])
        assert np.array_equal(np.repeat(np.arange(len(paths)), np.diff(off)), ei)
        assert np.array_equal(d["seeds"], seeds[ei])
        assert np.array_equal(a[:, 21], np.arange(len(a)) == off[ei+1]-1)
    splits = split_ids(paths, seeds, digest)
    mask = {k: np.zeros(len(a), bool) for k in (
        "close_cmd", "open_cmd", "small_ok", "basin_ok", "goal_ok",
        "small_on", "goal_on", "goal_off", "basin_off", "basin_on")}
    rows = []
    for i, path in enumerate(paths):
        start, stop = off[i:i+2]
        n = int(stop - start)
        ts = np.arange(n) / HZ
        assert np.allclose(clock[start:stop], ts, atol=1e-5, rtol=0)
        # Channel 14 is the left master target; -1 is zero opening. Exclude done.
        closed = np.isclose(a[start:stop-1, 14], -1., rtol=0, atol=1e-6)
        close, op = changes(closed)
        assert not closed[0] and not closed[-1] and len(close) == len(op) > 0
        assert np.all(close < op)
        mask["close_cmd"][start + close] = mask["open_cmd"][start + op] = True
        p = ROOT / path
        assert int(p.name) == seeds[i]
        with gzip.open(p / "episode.json.gz") as f:
            ep = json.load(f)
        assert ep["task"] == "B1" and ep["ended"]
        frames = ep["frames"]
        t = np.array([x["t"] for x in frames])
        vals = np.array([[x["values"][k] for k in ("small_a", "large_basin")] for x in frames])
        assert vals.dtype == np.bool_ and t[0] == 0 and np.all(np.diff(t) >= 0) and t[-1] >= ts[-1]
        small, basin = vals.T
        goal = small & basin
        assert not small[0] and basin[0] and goal[-1]
        si, _ = changes(small)
        bi, bo = changes(basin)
        gi, go = changes(goal)
        observed = np.searchsorted(t, ts + 1e-9, side="right") - 1
        for key, signal in (("small_ok", small), ("basin_ok", basin), ("goal_ok", goal)):
            mask[key][start:stop] = signal[observed]
        for key, at in (("small_on", si), ("goal_on", gi), ("goal_off", go),
                        ("basin_off", bo), ("basin_on", bi)):
            mask[key][start + event_steps(t[at], n)] = True
        rows.append(dict(episode=i, seed=int(seeds[i]), split=splits[i], frames=n,
                         close_cycles=len(close), first_close_s=ts[close[0]], close_s=ts[close[-1]],
                         first_open_s=ts[op[0]], open_s=ts[op[-1]], small_entries=len(si),
                         first_small_s=t[si[0]], basin_losses=len(bo),
                         basin_false_s=np.diff(t)[~basin[:-1]].sum(), goal_entries=len(gi),
                         first_goal_s=t[gi[0]], sustained_goal_s=t[gi[-1]],
                         stratum=(("before_open" if t[gi[0]] < ts[op[-1]] else "at_or_after_open")
                                  + ("_repeated_basin_loss" if len(bo) > 1 else "_single_or_no_basin_loss")),
                         first_goal_minus_open_s=t[gi[0]]-ts[op[-1]], done_s=ts[-1],
                         end_s=t[-1], source_path=path))
    mask["action_valid"] = a[:, 21] == 0
    mask["train_action"] = mask["action_valid"] & (splits[ei] == "train")
    mask["train_transition"] = mask["train_action"] & (
        mask["close_cmd"] | mask["open_cmd"] | mask["goal_on"] | mask["goal_off"]
        | mask["basin_on"] | mask["basin_off"])
    assert np.all(mask["goal_ok"] == (mask["small_ok"] & mask["basin_ok"]))
    assert not np.any(mask["train_transition"] & ~mask["train_action"])
    strata = Counter(r["stratum"] for r in rows if r["split"] == "train")
    report = dict(sha256=digest, hz=HZ, split_seed=1612, all=describe(rows),
                  train_strata=dict(strata),
                  by_split={k: describe([r for r in rows if r["split"] == k])
                            for k in sorted(set(splits))},
                  mask_counts={k: int(v.sum()) for k, v in mask.items()})
    with (OUT / "event_labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
                         for r in rows)
    np.savez_compressed(OUT / "event_masks.npz", episode_offset=off, episode_seeds=seeds,
                        episode_split=splits, source_sha256=digest, **mask)
    (OUT / "event_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()

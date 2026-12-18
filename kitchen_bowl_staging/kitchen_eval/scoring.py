"""Score timestamped semantic evidence. Geometry and contact extraction belong upstream."""
import math


def _all(values):
    if False in values:
        return False
    return None if None in values else True


def _ever(previous, current):
    if previous is True or current is True:
        return True
    return None if previous is None or current is None else False


def evaluate(task, episode):
    if not isinstance(episode, dict) or episode.get("task") != task["id"]:
        raise ValueError("Episode/task ID mismatch")
    frames = episode.get("frames")
    if not isinstance(frames, list) or not frames or type(episode.get("ended")) is not bool:
        raise ValueError("Expected a nonempty frames array and a boolean ended flag")
    rules = task["criteria"]
    keys = {r["id"] for r in rules}
    history = {r["id"]: False for r in rules if r["kind"] == "event"}
    incidents = {}
    timeline = []
    previous_t = -1
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Invalid frame {i}")
        t, values = frame.get("t"), frame.get("values")
        if type(t) not in (int, float) or not math.isfinite(t) or t <= previous_t or (i == 0 and t != 0):
            raise ValueError(f"Invalid timestamp at frame {i}")
        previous_t = t
        if not isinstance(values, dict) or values.keys() != keys:
            raise ValueError(f"Every criterion must be present at frame {i}; use null for unknown")
        if any(v is not None and type(v) is not bool for v in values.values()):
            raise ValueError(f"Non-boolean evidence at frame {i}")
        prior = history.copy()
        for rule in rules:
            key = rule["id"]
            if rule["kind"] == "event":
                # Catalog order puts each prerequisite before its dependents.
                evidence = history if rule.get("allow_same_sample") else prior
                eligible = _all([values[key], *(evidence[p] for p in rule.get("after", []))])
                history[key] = _ever(prior[key], eligible)
        states = {}
        for rule in rules:
            key = rule["id"]
            states[key] = (history[key] if key in history else
                           _all([values[key], *(history[p] for p in rule.get("after", []))]))
        changes = frame.get("incidents", [])
        if not isinstance(changes, list):
            raise ValueError(f"Invalid incidents at frame {i}")
        for change in changes:
            if not isinstance(change, dict) or not isinstance(change.get("id"), str) or not change["id"]:
                raise ValueError(f"Invalid incident at frame {i}")
            uid = change["id"]
            if change.get("phase") == "open" and uid not in incidents:
                incidents[uid] = "open"
            elif change.get("phase") == "recover" and incidents.get(uid) == "open":
                incidents[uid] = "recovered"
            else:
                raise ValueError(f"Invalid incident transition {uid} at frame {i}")
        known = None not in states.values()
        ended = episode["ended"] and i == len(frames) - 1
        passed = sum(v is True for v in states.values())
        timeline.append(dict(t=t, states=states, met=passed, total=len(keys),
                             progress=passed / len(keys) if known else None, ended=ended,
                             success=(passed == len(keys)) if ended and known else None,
                             incidents=len(incidents), recovered=sum(v == "recovered" for v in incidents.values())))
    return {"task": task["id"], "final": timeline[-1], "timeline": timeline}

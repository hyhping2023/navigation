"""Associate native policy logs after a server restart without renaming evidence.

The server-local episode counter may restart. Match every saved policy packet
against the case's simulator observation log before supplying report aliases.
This does not change sensor data, runtime sources, scores or trial ordering.
"""
import json
from pathlib import Path

from rgbnav.evaluation import read_json, write_json, sha256


def matches(folder, observations):
    by_frame = {r['index']: r for r in observations}
    lines = (folder / 'predictions.jsonl').read_text().splitlines()
    if not lines:
        return False
    fields = ('command_vw', 'reason', 'terminal', 'failure', 'controller_state')
    for line in lines:
        row = json.loads(line)
        observed = by_frame.get(row['frame'])
        if observed is None or observed['time_s'] != row['time_s']:
            return False
        if any(observed['policy_prediction'].get(k) != row.get(k) for k in fields):
            return False
    return True


def resolve(root, case):
    root = Path(root)
    episode = root / 'episodes' / case['id']
    if not (episode / 'complete.json').exists():
        raise ValueError('Only committed cases may be associated for reporting')
    observations = [json.loads(s) for s in (episode / 'observations.jsonl').read_text().splitlines()]
    candidates = [p for p in (root / 'policy_outputs').glob(f"episode_*_{case['task']['target']['name']}")
                  if not p.is_symlink() and (p / 'predictions.jsonl').is_file()]
    candidates = [p for p in candidates if matches(p, observations)]
    if len(candidates) != 1:
        raise ValueError(f"{case['id']}: expected one full-packet match, got {candidates}")
    return candidates[0]


def report_aliases(root):
    root = Path(root).resolve()
    manifest = read_json(root / 'manifest.json')
    records = []
    for number, case in enumerate(manifest['cases'], 1):
        native = resolve(root, case)
        canonical = root / 'policy_outputs' / f"episode_{number:03d}_{case['task']['target']['name']}"
        if canonical != native:
            if canonical.exists() or canonical.is_symlink():
                if canonical.resolve() != native.resolve():
                    raise ValueError(f'Existing report directory points to different evidence: {canonical}')
            else:
                canonical.symlink_to(native.name, target_is_directory=True)
        records.append(dict(case=case['id'], original_directory=str(native.relative_to(root)),
            report_directory=str(canonical.relative_to(root)),
            predictions_sha256=sha256(native / 'predictions.jsonl'),
            observations_sha256=sha256(root / 'episodes' / case['id'] / 'observations.jsonl'),
            all_original_policy_packets_matched=True))
    write_json(root / 'diagnostic_directory_mapping.json', dict(records=records,
        reason='server-local counter restarted after preserved policy error',
        original_directories_renamed=False, original_packets_modified=False,
        trial_retries=0, scores_unchanged=True))
    return records

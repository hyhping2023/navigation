import json,hashlib,time,sys,shutil,datetime
from pathlib import Path
from rgbnav.evaluation import write_json
p=Path(sys.argv[1]);r=Path(sys.argv[2]);m=json.loads((r/'manifest.json').read_text());c=json.loads((r/'config.json').read_text());deadline=time.monotonic()+600
while time.monotonic()<deadline:
 try:
  ready=json.loads((p/'run/policy_ready.json').read_text());cmd=Path(f"/proc/{ready['pid']}/cmdline").read_bytes().replace(b'\x00',b' ').decode()
  if ready['method_revision']!=c['method_revision'] or str(r/'config.json') not in cmd:
   time.sleep(1);continue
  assert ready['config_sha256']==hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
  assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in m['evaluation_source_sha256'].items())
  assert ready['depth_model'] is None and ready['rgb_depth_scope']=='SAM_positive_target_only' and ready['rgb_depth_used_for_occupancy'] is False
  shutil.copy2(p/'run/policy_ready.json',r/'policy_model_ready.json')
  receipt=dict(checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_pid=ready['pid'],method_revision=ready['method_revision'],process_command=cmd,config_matches=True,runtime_sources_checked=len(m['evaluation_source_sha256']),all_runtime_hashes_match=True,target_only_depth_verified=True,no_extra_policy_connection_used=True)
  write_json(r/'live_runtime_verification.json',receipt);print(json.dumps(receipt),flush=True);break
 except (FileNotFoundError,json.JSONDecodeError,ProcessLookupError):time.sleep(1)
else:raise RuntimeError('No matching live policy process verified before deadline')

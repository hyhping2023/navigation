"""Restore project path aliases after recreating the existing team-gpu7 container."""
import argparse,json,subprocess
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--container',default='team-gpu7');args=p.parse_args()
code='''import json,os,pathlib\npairs=[('/home/data/huangyehua/gpu-team-containers/data/team-gpu7','/workspace'),('/home/data/huangyehua/navigation','/workspace/navigation')]\nif not pathlib.Path('/workspace/navigation/AGENTS.md').is_file():raise RuntimeError('Expected local workspace bind is absent')\nchanged=[]\nfor name,target in pairs:\n p=pathlib.Path(name)\n if os.path.lexists(p):\n  if not p.is_symlink() or os.readlink(p)!=target:raise RuntimeError('Refusing to replace an existing path: '+name)\n else:\n  p.parent.mkdir(parents=True,exist_ok=True);p.symlink_to(target,target_is_directory=True);changed.append(name)\nprint(json.dumps({'aliases_verified':len(pairs),'aliases_created':changed,'host_mounts_changed':False,'container_restarted':False}))\n'''
r=subprocess.run(['docker','exec','-i','--user','0',args.container,'python3','-'],input=code,text=True)
raise SystemExit(r.returncode)

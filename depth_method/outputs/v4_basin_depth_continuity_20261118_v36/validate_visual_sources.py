"""Audit every delivered per-case Fabric request and unchanged material source."""
import argparse,hashlib,json,re
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--renderer',type=Path,required=True);a=p.parse_args();case=a.case.resolve();renderer=a.renderer.resolve();root=Path(__file__).resolve().parents[3]
 read=lambda p:json.loads(p.read_text());result=read(case/'result.json');timings=list(map(json.loads,(case/'lab3_camera/timings.jsonl').open()));ready=read(renderer/'ready.json');material=read(case.parents[1]/'metal_material_source_audit.json')
 aliases={str(case),'/home/data/huangyehua/navigation/'+str(case.relative_to(root)),'/workspace/navigation/'+str(case.relative_to(root))}
 candidates=[]
 for path in aliases:
  prefix=case.name+'_'+hashlib.sha256(path.encode()).hexdigest()[:12]+'_';files=sorted(renderer.glob(prefix+'*.pose_audit.json'))
  if files:candidates.append((path,prefix,files))
 assert len(candidates)==1,[(p,len(f))for p,_,f in candidates]
 alias,prefix,files=candidates[0];indices=[int(re.search(r'_(\d{6})\.pose_audit.json$',p.name)[1]) for p in files]
 assert indices==list(range(len(timings))) and len(files)==len(timings)>=result['frames']
 audits=[read(p) for p in files]
 assert all(v['passed'] and v['checked_descendants']==138 and v['max_world_matrix_error']<2e-5 for v in audits)
 assert ready['passed'] and ready['backend']=='isaacsim_rtx' and ready['robot_visual_binding_version']>=3 and ready['original_material_parameters_changed'] is False
 assert material['passed'] and material['material_parameters_changed'] is False and all(x['original_sha256_unchanged'] and x['identical_except_asset_paths'] for x in material['layers'])
 failures=[dict(file=str(p),record=read(p)) for p in renderer.glob(prefix+'*.error.json')]
 startup=renderer/'body_pose_audit_failure.json'
 output=dict(passed=True,case=str(case.relative_to(root)),delivered_camera_requests=len(files),native_observation_frames=result['frames'],all_capture_indices_contiguous=True,checked_descendants_per_request=138,maximum_world_matrix_error=max(v['max_world_matrix_error'] for v in audits),case_prefix=prefix,actual_container_case_path=alias,material_layers=len(material['layers']),original_material_bindings=len(material['metal_worktable_bindings']),original_shader_networks=len(material['original_material_shader_values']),material_parameters_changed=False,renderer=ready['backend'],robot_visual_binding_version=ready['robot_visual_binding_version'],registered_request_failures=failures,startup_pose_failure_separately_preserved=bool(startup.exists()),startup_pose_failure_file=str(startup) if startup.exists() else None,scope='All delivered GPUFabric descendant transforms and original material sources; terminalRGB must also be visually reviewed; not all-renderer light-transport equivalence')
 (case/'visual_source_validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in output.items() if k not in ['registered_request_failures']}))

if __name__=='__main__':main()

"""Build the user-requested frozen depth release before authorized result cleanup."""
from pathlib import Path
import datetime,hashlib,json,os,re,shutil

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'depth_method';F=D/'outputs/depth_v2final';RELEASE=D/'releases/rgbd-v2final'
V18=D/'outputs/depth_v2_arrival_region_20261106_v18'
RUNTIME=D/'outputs/depth_v2_runtime_execution_20261107_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def copy(source,target):target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)

def main():
    if F.exists() or RELEASE.exists():raise RuntimeError('Finalization destination must be new')
    F.mkdir(parents=True);RELEASE.mkdir(parents=True)
    (F/'history').mkdir();(F/'evidence').mkdir()
    # Preserve statements and metadata, rather than all preceding raw experiments.
    for name in ['AGENTS.md','README.md','depth_method/README.md']:
        copy(ROOT/name,F/'history'/name)
    registrations={}
    for p in sorted(D.glob('*.json')):
        if 'selection' in p.name or p.name.endswith('_experiment.json'):
            registrations[p.name]=read(p);copy(p,F/'history/registrations'/p.name)
    write(F/'history/registration_summary.json',registrations)
    copy(D/'final_selection.json',D/'releases/rgbd-v1/final_selection.json')
    write(F/'history/authorization.json',dict(user_request='总结一下现在的全部，固定最终版，删除前置的全部实验结果',
        scope='Depth navigation results only. Radar/memory/WAM datasets, code, assets and weights untouched.',
        prior_depth_raw_result_preservation_overridden_by_explicit_user_cleanup=True,
        new_native_navigation=0,new_model_calls=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    # Convert formerly accidental output dependencies into explicit permanent inputs.
    assets=D/'assets/validation';assets.mkdir(parents=True,exist_ok=True)
    copy(D/'outputs/release_validation_20261029.json',assets/'rgbd_v1_release_record.json')
    original=read(assets/'rgbd_v1_release_record.json')
    write(assets/'rgbd_v1_source_manifest.json',dict(source_sha256=original['source_sha256'],
        relocated={'final_selection.json':'releases/rgbd-v1/final_selection.json'},
        scope='17 unchanged compatibility source files plus relocated original V1 selection; final V2 selection is intentionally new'))
    copy(D/'outputs/femto_full36_20261029_preflight_v1/setup_manifest.json',assets/'full36_cases.json')
    copy(D/'outputs/femto_mount_preview_20261029_v4/classroom_femto_mount_preview.usda',D/'scenes/classroom_femto_nav.usda')
    copy(D/'outputs/nav3d_repair_v5_20261031_round31_v2/frozen_source/depth_method/femto_dev/stage2_body.py',D/'tests/fixtures/frozen_unscoped_stage2_body.py')
    old=D/'outputs/nav3d_repair_v5_20261031_round49/frozen_source'
    for name in ['depth_method/femto_dev/stage2_body.py','depth_method/femto_dev/three_stage.py',
                 'depth_method/femto_dev/stage2_required_volume.py','depth_method/rgbdnav/planning.py']:
        copy(old/name,assets/'r49_reference_source'/name)
    # Freeze precisely the source that produced the three v18 runs. No runtime
    # experiment, optimizations or new algorithm parameters are promoted.
    original_hashes=read(V18/'run_01/frozen_source_sha256.json')
    for name,digest in original_hashes.items():
        p=V18/'run_01/frozen_source'/name
        if sha(p)!=digest:raise RuntimeError('Original v18 source drift: '+name)
        copy(p,RELEASE/'source'/name)
    write(RELEASE/'original_v18_source_sha256.json',original_hashes)
    config=D/'config/femto_depth_v2_staged_recovery_v18.json'
    if sha(config)!=original_hashes[str(config.relative_to(ROOT))]:raise RuntimeError('v18 profile drift')
    copy(config,D/'config/method_v2final.json');copy(config,D/'config/method.json')
    # Only the launcher infrastructure path changes inside the capsule.
    launcher=RELEASE/'source/depth_method/scripts/launch_femto_nav3d.py'
    text=launcher.read_text();needle="ROOT/'depth_method/outputs/femto_mount_preview_20261029_v4/classroom_femto_mount_preview.usda'"
    if text.count(needle)!=1:raise RuntimeError('Expected original scene path once')
    launcher.write_text(text.replace(needle,"ROOT/'depth_method/scenes/classroom_femto_nav.usda'"))
    write(RELEASE/'source_sha256.json',{name:sha(RELEASE/'source'/name) for name in original_hashes})
    write(RELEASE/'source_changes.json',dict(navigation_algorithm_changed=False,parameters_changed=False,
        changed=[dict(path=str(launcher.relative_to(RELEASE/'source')),reason='Relocate unchanged required scene input out of deleted experiment results',
                      before=original_hashes[str(launcher.relative_to(RELEASE/'source'))],after=sha(launcher))]))
    for source,relative in [(ROOT/'our_method/third_party/sam3','our_method/third_party/sam3'),
                            (ROOT/'our_method/rgbnav/weights','our_method/rgbnav/weights')]:
        p=RELEASE/'source'/relative;p.parent.mkdir(parents=True,exist_ok=True);p.symlink_to(source,target_is_directory=True)
    # Keep only the selected version's direct evidence and the last unaccepted
    # runtime study. Atomic rename avoids another multi-gigabyte duplicate.
    locations={V18:F/'evidence/v18',RUNTIME:F/'evidence/runtime_v2'}
    for old,new in locations.items():old.rename(new)
    repaired=[]
    for target in locations.values():
        for parent,dirs,files in os.walk(target,followlinks=False):
            for name in dirs+files:
                p=Path(parent)/name
                if not p.is_symlink():continue
                raw=p.readlink();resolved=(p.parent/raw).resolve(strict=False) if not raw.is_absolute() else raw
                for before,after in locations.items():
                    try:rel=resolved.relative_to(before)
                    except ValueError:continue
                    p.unlink();p.symlink_to(after/rel,target_is_directory=True);repaired.append(str(p.relative_to(F)));break
    write(F/'history/relocated_internal_links.json',repaired)
    # All other old depth output entries and run preparation artifacts are
    # concrete deletion targets. Never recurse through a top-level symlink.
    targets=[p for p in sorted((D/'outputs').iterdir()) if p!=F]
    targets+=list(sorted((D/'run').iterdir())) if (D/'run').exists() else []
    plan=dict(scope='User-authorized deletion of every preceding depth result after final source and selected evidence were saved',
        keep=[str(F.relative_to(ROOT)),str(RELEASE.relative_to(ROOT))],
        targets=[dict(path=str(p.relative_to(ROOT)),is_symlink=p.is_symlink(),directory=p.is_dir()) for p in targets],
        excluded_projects=['our_method','memory-bench','wam_nav','classroom_scene','our_method_startup_*'],
        follow_symlinks=False,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(F/'cleanup_plan.json',plan)
    write(F/'freeze_receipt.json',dict(selected_version='rgbd-v2final',policy_revision='rgbd-v2-staged-recovery-dev-v18',
        original_source_files=len(original_hashes),source_manifest_sha256=sha(RELEASE/'source_sha256.json'),
        canonical_config_sha256=sha(D/'config/method_v2final.json'),navigation_algorithm_changed=False,
        scene_moved_without_content_change=True,real_time_accepted=False,native_navigation_executions=0,
        cleanup_targets=len(targets),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print(json.dumps(dict(frozen='rgbd-v2final',source_files=len(original_hashes),cleanup_targets=len(targets))))

if __name__=='__main__':main()

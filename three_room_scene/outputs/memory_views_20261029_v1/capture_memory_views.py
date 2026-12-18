"""Capture new ordinary RGB viewpoints in a session layer; no scene mutation."""
import asyncio,json,os,traceback
from pathlib import Path


async def run():
    import carb,omni.kit.app,omni.usd
    from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
    from pxr import Gf,UsdGeom
    app=omni.kit.app.get_app();out=Path(os.environ['MEMORY_VIEW_OUTPUT'])
    def write(name,value):(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    try:
        plan=json.loads((out/'capture_plan.json').read_text())
        context=omni.usd.get_context();ok,error=await context.open_stage_async(os.environ['MEMORY_VIEW_SCENE'])
        if not ok:raise RuntimeError(error)
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        assert not stage.GetCompositionErrors()
        settings=carb.settings.get_settings()
        for k,v in {'/rtx/rendermode':'RealTimePathTracing','/rtx/post/tonemap/op':4,'/rtx/post/tonemap/filmIso':180,'/rtx/rtpt/maxBounces':4,'/rtx/post/aa/op':3,'/app/viewport/grid/enabled':False}.items():settings.set(k,v)
        viewport=get_active_viewport();viewport.fill_frame=False;viewport.resolution=(1440,900)
        captures=[]
        for s in plan['views']:
            cam=UsdGeom.Camera.Define(stage,'/World/MemoryReview/'+s['id'])
            cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*s['eye']),Gf.Vec3d(*s['target']),Gf.Vec3d(0,0,1)).GetInverse())
            cam.CreateHorizontalApertureAttr(36);cam.CreateVerticalApertureAttr(22.5);cam.CreateFocalLengthAttr(18);cam.CreateClippingRangeAttr(Gf.Vec2f(.03,100))
            viewport.camera_path=str(cam.GetPath())
            write('progress.json',dict(status='rendering',camera=s['id']))
            for _ in range(70 if not captures else 35):await app.next_update_async()
            path=out/(s['id']+'.png');capture=capture_viewport_to_file(viewport,str(path));await capture.wait_for_result()
            for _ in range(150):
                if path.exists() and path.stat().st_size:break
                await app.next_update_async();await asyncio.sleep(.01)
            assert path.exists();captures.append(dict(id=s['id'],file=path.name,bytes=path.stat().st_size))
        write('capture_receipt.json',dict(status='completed',captures=captures,new_navigation_episodes=0,robot_spawned=False,composition_errors=[],scope='New static RGB views in existing geometry; cameras are not calibrated Femto streams; setup camera poses are never sent to memory evaluator.'))
        write('progress.json',dict(status='completed',captures=len(captures)))
    except Exception:write('error.json',dict(status='failed',traceback=traceback.format_exc()))
    finally:app.post_quit()


if __name__=='__main__':_memory_view_task=asyncio.ensure_future(run())

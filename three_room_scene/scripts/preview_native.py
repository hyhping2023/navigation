"""Isolated Kit execution: RTX views and native PhysX scene queries only."""
import asyncio,json,math,os,traceback
from pathlib import Path


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


async def run():
    import carb
    import omni.kit.app,omni.usd,omni.timeline,omni.physx
    from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    app=omni.kit.app.get_app();out=Path(os.environ['THREE_ROOM_OUTPUT']);scene=Path(os.environ['THREE_ROOM_SCENE'])
    try:
        for _ in range(25):await app.next_update_async()
        context=omni.usd.get_context();timeline=omni.timeline.get_timeline_interface()
        timeline.stop();timeline.commit()
        write(out/'progress.json',dict(status='opening_stage'))
        ok,error=await context.open_stage_async(str(scene))
        if not ok:raise RuntimeError(error)
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        assert not stage.GetCompositionErrors(),str(stage.GetCompositionErrors())
        settings=carb.settings.get_settings();settings.set('/rtx/rendermode','RealTimePathTracing');settings.set('/rtx/post/tonemap/op',4);settings.set('/rtx/post/tonemap/filmIso',180);settings.set('/rtx/rtpt/maxBounces',4);settings.set('/rtx/post/aa/op',3);settings.set('/app/runLoops/main/rateLimitEnabled',False)
        settings.set('/app/viewport/grid/enabled',False)
        viewport=get_active_viewport();viewport.fill_frame=False;viewport.resolution=(1440,900)
        viewport.camera_path='/World/Cameras/Overview'
        for _ in range(100):await app.next_update_async()
        names=['Overview','Plan','Kitchen','Bathroom','Restroom','Corridor','KitchenRobot','BathroomRobot','RestroomRobot']
        captures=[]
        for name in names:
            write(out/'progress.json',dict(status='rendering',camera=name))
            viewport.camera_path='/World/Cameras/'+name
            for _ in range(35):await app.next_update_async()
            path=out/(name+'.png');capture=capture_viewport_to_file(viewport,str(path));await capture.wait_for_result()
            for _ in range(150):
                if path.exists() and path.stat().st_size:break
                await app.next_update_async();await asyncio.sleep(.01)
            assert path.exists(),str(path);captures.append(dict(camera=name,file=path.name,bytes=path.stat().st_size))
        write(out/'progress.json',dict(status='initializing_native_physics'))
        SM.setup_simulation(dt=1/60,device='cpu');SM.enable_fabric(True)
        timeline.set_auto_update(False);timeline.play();timeline.commit();await app.next_update_async();SM.initialize_physics()
        for _ in range(30):SM.step(update_fabric=True)
        query=omni.physx.get_physx_scene_query_interface()
        floor_checks=[]
        for name,xy in [('kitchen',[3.3,3.7]),('bathroom',[9.4,5.8]),('restroom',[9.4,1.9]),('corridor',[7,4])]:
            hit=query.raycast_closest(carb.Float3(*xy,1),carb.Float3(0,0,-1),2.)
            floor_checks.append(dict(room=name,hit=bool(hit['hit']),collision=str(hit.get('collision','')),height_m=float(hit['position'][2]) if hit['hit'] else None))
        paths={
          'entry_to_kitchen':[[7,.9],[7,2.2],[5.1,2.2],[4.0,3.7],[3.3,3.7]],
          'kitchen_to_bathroom':[[3.3,3.7],[4.0,3.7],[5.1,2.2],[7,2.2],[7,5.8],[9.4,5.8]],
          'bathroom_to_restroom':[[9.4,5.8],[7,5.8],[7,1.9],[9.4,1.9]],
          'restroom_to_kitchen':[[9.4,1.9],[7,1.9],[7,2.2],[5.1,2.2],[4,3.7],[3.3,3.7]]}
        a,b,c,d=[-.2985,-.2375,.2775,.2375];margin=.04
        local_center=((a+c)/2,(b+d)/2);half=((c-a)/2+margin,(d-b)/2+margin,.55)
        def overlaps(x,y,yaw):
            hits=[]
            def callback(hit):
                path=str(hit.collision)
                if path!='/World/Structure/Foundation':hits.append(path)
                return True
            px=x+local_center[0]*math.cos(yaw)-local_center[1]*math.sin(yaw)
            py=y+local_center[0]*math.sin(yaw)+local_center[1]*math.cos(yaw)
            query.overlap_box(carb.Float3(*half),carb.Float3(px,py,.60),carb.Float4(0,0,math.sin(yaw/2),math.cos(yaw/2)),callback,False)
            return sorted(set(hits))
        routes=[]
        for name,points in paths.items():
            failed=[];count=0
            for first,last in zip(points,points[1:]):
                distance=math.dist(first,last);n=max(2,math.ceil(distance/.05));yaw=math.atan2(last[1]-first[1],last[0]-first[0])
                for i in range(n+1):
                    t=i/n;x=first[0]*(1-t)+last[0]*t;y=first[1]*(1-t)+last[1]*t
                    hits=overlaps(x,y,yaw);count+=1
                    if hits:failed.append(dict(xy=[x,y],yaw=yaw,hits=hits))
            # Static full rotations at each corner, sampled every 15 degrees.
            for x,y in points:
                for j in range(24):
                    yaw=j*math.pi/12;hits=overlaps(x,y,yaw);count+=1
                    if hits:failed.append(dict(xy=[x,y],yaw=yaw,hits=hits))
            routes.append(dict(id=name,waypoints_xy=points,sampled_poses=count,collision_queries_failed=failed,passed=not failed))
        rotation_hits=[]
        for j in range(36):
            hits=overlaps(7,.9,j*math.pi/18)
            if hits:rotation_hits.append(dict(yaw=j*math.pi/18,hits=hits))
        active=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()!=False]
        result=dict(status='completed_scene_inspection',scene=str(scene),captures=captures,
            composition_errors=[],floor_checks=floor_checks,route_checks=routes,
            spawn_rotation_failures=rotation_hits,active_dynamic_bodies=active,
            collision_probe_half_extent_m=half,collision_probe_height_band_m=[.05,1.15],
            all_checks_passed=all(x['hit'] for x in floor_checks) and all(x['passed'] for x in routes) and not rotation_hits and not active,
            environment_rooms=3,new_navigation_episodes=0,
            scope='RTX static scene views and native PhysX static overlap/raycast queries; no robot dynamics, controller, SLAM or autonomous navigation evaluation. Pose sampling is discrete, not continuous-motion certification.')
        write(out/'inspection.json',result);write(out/'progress.json',dict(status='complete',all_checks_passed=result['all_checks_passed']))
        timeline.stop();timeline.set_auto_update(True);print('THREE_ROOM_INSPECTION_COMPLETE',json.dumps(result),flush=True)
    except Exception:
        error=dict(status='failed',traceback=traceback.format_exc());write(out/'error.json',error);print(error['traceback'],flush=True)
    finally:app.post_quit()


if __name__=='__main__':_three_room_task=asyncio.ensure_future(run())

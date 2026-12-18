"""C1-like scans from native PhysX scene queries, with static CAD self occlusion.

The simulator uses the moving mount transform internally, as a sensor does.
Only local noisy measured points leave this module; world poses, hit identities
and the collision scene are never policy inputs. Not a certified C1 twin.
"""
import hashlib
import json
from pathlib import Path
import time
import numpy as np


def quaternion_matrix(q):
    w,x,y,z=np.asarray(q,float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


class C1Simulator:
    def __init__(self,stage,base_path,config):
        import omni.physx
        from pxr import UsdGeom,UsdPhysics,Gf
        self.config=config;self.settings=config['lidar'];self.base_path=base_path
        self.query=omni.physx.get_physx_scene_query_interface()
        path=Path(__file__).resolve().parents[1]/self.settings['self_occlusion_file']
        mask=json.loads(path.read_text());self.angles=np.array(mask['angles_rad'])
        self.self_ranges=np.array([r if r is not None else np.inf for r in mask['self_range_m']])
        self.directions=np.column_stack([np.cos(self.angles),np.sin(self.angles),np.zeros(len(self.angles))])
        self.translation=np.asarray(self.settings['base_from_lidar_translation_m'])
        self.random=np.random.default_rng(self.settings['seed']);self.sequence=0
        # Approximate housing and short mount; optical window remains open.
        root=UsdGeom.Xform.Define(stage,base_path+'/C1Mount')
        xf=UsdGeom.Xformable(root);xf.AddTranslateOp().Set(Gf.Vec3d(*self.translation))
        for name,xyz,size in [('Bracket',[0,0,-.040],[.065,.065,.020]),('Base',[0,0,-.0207],[.0556,.0556,.0182])]:
            shape=UsdGeom.Cube.Define(stage,str(root.GetPath())+'/'+name);shape.CreateSizeAttr(1.)
            shape.CreateDisplayColorAttr([Gf.Vec3f(.18,.22,.25)])
            ops=UsdGeom.Xformable(shape);ops.AddTranslateOp().Set(Gf.Vec3d(*xyz));ops.AddScaleOp().Set(Gf.Vec3f(*size))
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        cap=UsdGeom.Cylinder.Define(stage,str(root.GetPath())+'/TopCap');cap.CreateRadiusAttr(.025);cap.CreateHeightAttr(.010)
        UsdGeom.Xformable(cap).AddTranslateOp().Set(Gf.Vec3d(0,0,.0065));cap.CreateDisplayColorAttr([Gf.Vec3f(.12,.14,.16)])
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        self.receipt=dict(backend='native_PhysX_scene_query',model=self.settings['model'],native_vendor_certified=False,
            scan_hz=10,samples_per_scan=500,angular_increment_deg=.72,min_range_m=.05,max_range_m=12.,
            scan_center_base_m=self.translation.tolist(),instantaneous_scan=True,rolling_scan_distortion_simulated=False,
            static_robot_cad_self_occlusion=True,self_occlusion_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            self_occluded_beams=int(np.isfinite(self.self_ranges).sum()),robot_arms_frozen=True,
            noise_model=self.settings['noise_model'],collision_geometry_source='current live PhysX scene',
            simulator_mount_transform_used_in_sensor_only=True,world_pose_sent_to_policy=False,
            optical_depth_sensor_enabled=False,height_coverage='single horizontal scan layer; not full-height clearance')

    def capture(self,robot,time_s):
        start=time.perf_counter()
        position,orientation=robot.get_world_poses()
        position=position.numpy()[0];rotation=quaternion_matrix(orientation.numpy()[0])
        origin=position+self.translation@rotation.T;directions=self.directions@rotation.T
        measured=np.full(500,np.nan,np.float32);kinds=np.zeros(500,np.uint8)
        for i,direction in enumerate(directions):
            hits=[];errors=[]
            def callback(hit):
                try:
                    path=str(hit.collision)
                    if not path.startswith(self.base_path.rsplit('/DemoPhysics/Base',1)[0]):
                        hits.append(float(hit.distance))
                except Exception as error:errors.append(str(error))
                return True
            self.query.raycast_all(tuple(float(x) for x in origin),tuple(float(x) for x in direction),float(self.settings['max_range_m']),callback)
            if errors:raise RuntimeError('Native laser callback failed: '+errors[0])
            environment=min(hits,default=np.inf);own=self.self_ranges[i]
            nearest=min(environment,own)
            if np.isfinite(nearest) and nearest>=self.settings['min_range_m']:
                measured[i]=nearest;kinds[i]=2 if own<=environment else 1
        # Bounded noise + quantization, explicitly an approximate error model.
        valid=np.isfinite(measured);quantum=self.settings['range_quantization_m']
        amplitude=self.settings['measurement_bound_m']-quantum/2
        measured[valid]=np.round((measured[valid]+self.random.uniform(-amplitude,amplitude,int(valid.sum())))/quantum)*quantum
        points=(self.directions*measured[:,None]).astype(np.float32)
        self.sequence+=1
        return points,dict(ranges_m=measured,kind=kinds,angles_rad=self.angles.astype(np.float32),
            sequence=np.array(self.sequence),time_s=np.array(time_s),capture_wall_s=np.array(time.perf_counter()-start))

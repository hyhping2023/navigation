"""Privileged setup-side sampling; never import this module into a policy."""
import itertools
import math
import numpy as np


def disk_clearance(xy,rectangles):
    r=np.asarray([q['xyxy'] for q in rectangles]);p=np.asarray(xy)
    delta=np.maximum(np.maximum(r[:,:2]-p,p-r[:,2:]),0)
    return float(np.linalg.norm(delta,axis=1).min())


def generate(source,seed=2026102907):
    rng=np.random.default_rng(seed);rectangles=source['geometry']['rectangles'];radius=.51
    goals={'fridge':[1.25,4.40],'board':[1.20,4.08],'sink':[1.20,2.70]}
    # All accepted end poses in the 8 cm evaluation zone must also permit spin.
    for xy in goals.values():
        if disk_clearance(xy,rectangles)<radius+.08:raise ValueError('Station zone cannot guarantee next startup rotation')
    cases=[];rejections=[]
    def sample(group,region):
        for _ in range(5000):
            x0,x1,y0,y1=region;xy=[rng.uniform(x0,x1),rng.uniform(y0,y1)]
            clearance=disk_clearance(xy,rectangles)
            if clearance>=radius:return xy,clearance
            rejections.append({'group':group,'xy':xy,'clearance_m':clearance})
        raise ValueError('No clear rotation spawn in region '+str(region))
    def add(group,target,region,source_station=None):
        xy,clearance=sample(group,region);yaw=math.pi/2+rng.uniform(-.08,.08) if group in ['door_cold_start','station_transfer_continuous_session'] else rng.uniform(-math.pi,math.pi)
        index=sum(c['group']==group for c in cases)+1
        item={'id':f'{group}_{index:02d}','group':group,'start_xy':xy,'start_yaw':float(yaw),'target':target,
            'source_station':source_station,'spawn_disk_clearance_m':clearance,'declared_rotation_radius_m':.50,
            'setup_and_scoring_only':True}
        if source_station is not None:
            item['warmup_category']=source_station;item['source_arrival_zone_xy']=goals[source_station]
            item['no_teleport_after_warmup']=True
        item['evaluation_goal_xy']=goals[target];cases.append(item)
    door=(.94,1.06,.65,.85)
    for target in goals:
        for _ in range(4):add('door_cold_start',target,door)
    for src,dst in itertools.permutations(goals,2):
        for _ in range(2):add('station_transfer_continuous_session',dst,door,src)
    for target in list(goals)*2:add('desk_random_cold_start',target,(7.05,7.40,1.0,4.65))
    regions={'fridge':(.95,1.3,4.25,4.45),'board':(.95,1.30,3.75,4.15),'sink':(.95,1.30,2.45,2.90)}
    for src,dst in itertools.permutations(goals,2):add('workarea_random_cold_start',dst,regions[src])
    return {'revision':'femto-clear-spin-cases-v1','seed':seed,'scene':source['scene'],'groups':{'door_cold_start':12,'station_transfer_continuous_session':12,'desk_random_cold_start':6,'workarea_random_cold_start':6},
        'group_weights':{'door_cold_start':.4,'station_transfer_continuous_session':.4,'desk_random_cold_start':.1,'workarea_random_cold_start':.1},
        'rotation_contract':{'guaranteed_radius_m':.50,'setup_sampling_radius_m':radius,'station_arrival_tolerance_m':.08,'static_scene':True,'fixed_arms':True,'geometry_source':'setup-side conservative collider AABBs; native certification still required'},
        'policy_payload_keys':['rgb','depth_m','time_s','rgb_time_s','depth_time_s','sequence'],
        'cases':cases,'sampling_rejections':rejections,'native_certification_complete':False,'navigation_runs':0}

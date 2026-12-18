import sys,time,json,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from test_startup_escape import recorded_escape_grid
from rgbnav.startup_egress import StartupEgressChecker
s=(ROOT/'rgbnav/startup_route.py').read_text().replace("next_cost=cost+abs(distance)*(1.15 if distance<0. else 1.)+.10*abs(angle)+.004", "next_cost=cost+(max(abs(distance)/(.08 if distance>0 else .06),abs(angle)/.30)+.02 if distance else abs(angle)/.60+.12)+(.35 if distance and direction and next_direction!=direction else 0.)").replace("return float(np.min(np.linalg.norm(delta,axis=1)+.07*np.minimum(error,math.pi-error)))", "return float(np.min(np.linalg.norm(delta,axis=1)/.08+.20*np.minimum(error,math.pi-error)))")
m=types.ModuleType('rgbnav._time_probe');m.__package__='rgbnav';exec(compile(s,'<time-cost-probe>','exec'),m.__dict__);results=[]
for name in ['startup112_fine_connection','startup049_escape']:
 g,p=recorded_escape_grid(name);g.config['startup_active_observation']['efficient_route_search']=True;r=m.StartupRoute(g.config);start=time.monotonic();path=r.plan(StartupEgressChecker(g,[0.,0.]),p,.5067096472246969,.2,time_left=9.4 if '112' in name else 25.)
 item=dict(fixture=name,found=path is not None,wall=time.monotonic()-start,info=r.info,path=None if path is None else path.tolist());results.append(item);print(json.dumps(item),flush=True)
(ROOT/'outputs/startup_observability_optimization_20261028_v1/time_cost_probe_results.json').write_text(json.dumps(results,indent=2)+'\n')

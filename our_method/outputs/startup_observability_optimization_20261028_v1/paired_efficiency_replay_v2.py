import sys,time,json,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from test_startup_escape import recorded_escape_grid
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_route import StartupRoute
from rgbnav.arc_planner import checked_arc_prefix
old=ROOT/'outputs/startup_escape_20261028_v12';cfg=json.loads((old/'manifest.json').read_text())['adapter_config'];m=types.ModuleType('rgbnav._old_route_replay');m.__package__='rgbnav';exec(compile((old/'source_snapshot/rgbnav/startup_route.py').read_text(),'<v12-frozen-route>','exec'),m.__dict__)
results=[]
for name in ['startup049_escape','startup112_fine_connection']:
 item=dict(fixture=name,scope='Paired read-only original C1 map replay; not a physical execution')
 for label,cls in [('previous',m.StartupRoute),('current',StartupRoute)]:
  g,p=recorded_escape_grid(name)
  if label=='previous':g.config=cfg
  c=StartupEgressChecker(g,[0.,0.]);r=cls(g.config);start=time.monotonic();path=r.plan(c,p,.5067096472246969,.2,time_left=9.4 if '112' in name else 25.)
  item[label]=dict(found=path is not None,wall_s=time.monotonic()-start,info=r.info,full_edges_checked=path is not None and checked_arc_prefix(c,path)[1] is None)
 results.append(item);print(json.dumps(item),flush=True)
(ROOT/'outputs/startup_observability_optimization_20261028_v1/paired_efficiency_replay_v2.json').write_text(json.dumps(results,indent=2)+'\n')

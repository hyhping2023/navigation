"""Opt-in interpretation of coarse overlap followed by exact required proofs."""
from collections import OrderedDict
from time import perf_counter
import json
import numpy as np
from femto_dev.three_stage import inside_boxes
from .contracts import State
from .required_volume import required_parts,inside_fixed_prior,inside_physical_body,occupied_status,subdivide_prism
from .proof_cache import VolumeProofCache
from .rejection_audit import part_record


class RequiredVolumeAssessment:
    def __init__(self,checker):
        self.checker=checker;self.grid=checker.grid;self.settings=checker.traversability
        base=checker.base_index
        self.proofs=(base.required.proofs if base is not None and getattr(base,'refinement_enabled',False)
                     else VolumeProofCache(self.settings.get('source_volume_cache_entries',50000),
                                           self.settings.get('source_volume_cache_bytes',64*1024*1024)))
        self.reports=OrderedDict();self.context=None;self.queries=0;self.cache_hits=0
        self.partitioned=OrderedDict()
        self.rejection_queries=0;self.early_rejections=0;self.rejection_wall_s=0.

    def reject_if_occupied(self,pose,stamp,budget):
        """Probe occupied intersections before unrelated free-volume proofs.

        None means no early verdict, never a free certificate. Full assessment
        remains mandatory on the accepting path and for observation planning.
        """
        began=perf_counter();g=self.grid;x=self.checker;pose=np.asarray(pose,float)
        stamp=g.time if stamp is None else float(stamp);budget=g.pose_budget if budget is None else float(budget)
        if (pose.shape!=(3,) or not np.isfinite(pose).all() or
                not np.isfinite([stamp,budget]).all() or stamp<g.time or budget<g.pose_budget-1e-12):
            raise ValueError('Finite pose and current or future evidence horizon required')
        self.rejection_queries+=1
        indices,_=x._indices(pose)
        if indices is None:return None
        g.refresh_occupancy(indices)
        parts=list(required_parts(g,x.boxes,pose,indices[g.occupied[tuple(indices.T)]]))
        for ordinal,part in enumerate(parts):
            state,envelope=occupied_status(g,part,x.anchor)
            if state not in ('UNCERTAINTY_OVERLAP','OCCUPIED_DETAILS_UNAVAILABLE'):continue
            measured=envelope is not None and envelope.get('kind')=='MEASURED_POINT'
            record=part_record(g,part,state,envelope)
            elapsed=perf_counter()-began;self.early_rejections+=1;self.rejection_wall_s+=elapsed
            return dict(valid=False,reason=('v2_measured_slice_point_intersects_required_volume' if measured else
                    'v2_occupied_uncertainty_intersects_required_volume'),
                v2_state=(State.OCCUPIED if measured else State.UNCERTAINTY_OVERLAP).value,
                missing_xyz=np.empty((0,3)),occupied_xyz=np.array([(part['cell_low']+part['cell_high'])/2]),
                map_revision=g.revision,evidence_revision=getattr(g,'evidence_revision',0),
                query_pose_se2=pose.tolist(),required_volume_audit=[record],first_blocker=record,
                assessment_complete=False,assessment_mode='execution_rejection_only',
                occupied_parts_checked=ordinal+1,occupied_parts_total=len(parts),
                unchecked_parts_not_classified=True,query_wall_s=elapsed,
                evidence_evaluated_at_s=stamp,evidence_evaluated_budget_m=budget)
        self.rejection_wall_s+=perf_counter()-began
        return None

    def prove_part(self,vertices,stamp,budget,deadline):
        g=self.grid
        proof=self.proofs.certify(g,vertices,stamp,budget)
        if proof['valid'] or not self.settings.get('subdivide_free_proofs',True):return proof
        key=(g.geometry_epoch,self.proofs.contract(g),np.asarray(vertices).tobytes())
        saved=self.partitioned.get(key)
        if saved is not None:
            current={int(s[2]):s for s in g.archive}
            def eligible(child):
                witnesses=[w for w in child['witnesses'] if w['sequence'] in current and
                    0<=stamp-w['time_s']<=g.dev['static_memory_max_s'] and
                    -1e-12<=budget-w['pose_budget_m']<=g.dev['static_pose_budget_m']]
                return any(stamp-w['time_s']<=g.p['free_age_s'] for w in witnesses) or len(witnesses)>=g.dev['static_min_observations']
            if all(eligible(child) for child in saved['partition_proofs']):
                self.partitioned.move_to_end(key);return saved
            del self.partitioned[key]
        children=[]
        for child in subdivide_prism(vertices,self.settings.get('free_subdivision_m',.01)):
            if perf_counter()>deadline:
                return dict(valid=False,pending=True,witnesses=proof['witnesses'],
                            qualification='subdivision_budget_exhausted',volume_only=True,free_voxel_written=False)
            part=self.proofs.certify(g,child,stamp,budget)
            if not part['valid']:return dict(part,failed_subvolume_vertices_m=child.tolist())
            children.append(dict(part,vertices_m=child.tolist()))
        if not children:return proof
        result=dict(valid=True,qualification='complete_source_backed_partition',partition_proofs=children,
                    volume_only=True,free_voxel_written=False)
        self.partitioned[key]=result
        while len(self.partitioned)>128:self.partitioned.popitem(last=False)
        return result

    def stats(self):
        return dict(queries=self.queries,report_cache_hits=self.cache_hits,proof_cache=self.proofs.stats(),
                    positive_partition_certificates=len(self.partitioned),
                    execution_rejection_queries=self.rejection_queries,early_execution_rejections=self.early_rejections,
                    execution_rejection_wall_s=self.rejection_wall_s,
                    partition_certificate_bytes=sum(len(json.dumps(v)) for v in self.partitioned.values()))

    def assess(self,pose,refine,stamp,budget):
        began=perf_counter();g=self.grid;x=self.checker;pose=np.asarray(pose,float)
        stamp=g.time if stamp is None else float(stamp);budget=g.pose_budget if budget is None else float(budget)
        if not np.isfinite([stamp,budget]).all() or stamp<g.time or budget<g.pose_budget-1e-12:
            raise ValueError('A required-volume query needs a current or future finite evidence horizon')
        context=(g.geometry_epoch,g.revision,getattr(g,'evidence_revision',0),g.time,g.pose_budget,
                 x.body.signature,self.proofs.contract(g),None if x.anchor is None else tuple(x.anchor))
        if context!=self.context:self.reports.clear();self.context=context
        key=(*pose,bool(refine),stamp,budget)
        if key in self.reports:
            self.cache_hits+=1;self.reports.move_to_end(key);return self.reports[key]
        self.queries+=1
        indices,_=x._indices(pose)
        if indices is None:
            return dict(valid=False,reason='map_boundary',v2_state=State.OUT_OF_MAP.value,
                        missing_xyz=np.empty((0,3)),occupied_xyz=np.empty((0,3)),map_revision=g.revision)
        g.refresh_occupancy(indices)
        xyz=np.column_stack((g.xy(indices[:,:2]),g.z[indices[:,2]]))
        c,s=np.cos(g.current_pose[2]),np.sin(g.current_pose[2]);rot=np.array([[c,-s],[s,c]])
        local=xyz.copy();local[:,:2]=(xyz[:,:2]-g.current_pose[:2])@rot
        own=inside_boxes(local,x.physical_boxes,
            whole_half=[g.resolution/2*(abs(c)+abs(s))]*2+[g.z_resolution/2])
        prior=x._prior(xyz,[g.resolution/2,g.resolution/2,g.z_resolution/2],pose)
        occupied=g.occupied[tuple(indices.T)]
        free=np.zeros(len(indices),bool)
        needed=~(own|prior|occupied)
        if needed.any():free[needed]=g.qualify_coarse(indices[needed],stamp,budget)
        # Occupancy is interpreted before self/prior exemptions. A coarse hit
        # cannot be removed by an assumed footprint or a ground classification.
        pending=occupied|~(free|own|prior)
        pieces=list(required_parts(g,x.boxes,pose,indices[pending]))
        records=[];missing=[];hits=[];conflicts=[];coarse_only=0
        counts=dict(required_parts=len(pieces),coarse_overlap_only=0,uncertainty_overlap=0,
                    occupied_details_unavailable=0,prior_or_self=0,measured_free=0,unobserved=0,pending=0,
                    measured_point_overlap=0,measurement_uncertainty_only=0)
        ready=[]
        for part in pieces:
            state,envelope=occupied_status(g,part,x.anchor)
            if state in ('UNCERTAINTY_OVERLAP','OCCUPIED_DETAILS_UNAVAILABLE'):
                counts['uncertainty_overlap' if envelope is not None else 'occupied_details_unavailable']+=1
                if envelope is not None and envelope.get('kind')=='MEASURED_POINT':counts['measured_point_overlap']+=1
                if envelope is not None and envelope.get('kind')=='MEASUREMENT_UNCERTAINTY':counts['measurement_uncertainty_only']+=1
                record=part_record(g,part,state,envelope);records.append(record);conflicts.append(record)
                hits.append((part['cell_low']+part['cell_high'])/2)
            else:
                if state=='COARSE_OVERLAP_ONLY':coarse_only+=1
                ready.append((part,envelope))
        limit=int(self.settings.get('maximum_required_parts',4096))
        wall=float(self.settings.get('soft_query_budget_s',1.0))
        exhausted=False
        for i,(part,envelope) in enumerate(ready):
            if inside_fixed_prior(g,part['vertices'],x.anchor) or inside_physical_body(g,part['vertices']):
                counts['prior_or_self']+=1;continue
            if not refine or i>=limit or perf_counter()-began>wall:
                exhausted=True;counts['pending']+=1
                records.append(part_record(g,part,'PENDING',envelope));continue
            proof=self.prove_part(part['vertices'],stamp,budget,began+wall)
            if proof['valid']:
                counts['measured_free']+=1
                records.append(part_record(g,part,'CERTIFIED_FREE',envelope,proof))
            elif proof.get('pending',False):
                exhausted=True;counts['pending']+=1
                records.append(part_record(g,part,'PENDING',envelope,proof))
            else:
                counts['unobserved']+=1;missing.append((part['vertices'].min(0)+part['vertices'].max(0))/2)
                records.append(part_record(g,part,'UNOBSERVED',envelope,proof))
        counts['coarse_overlap_only']=coarse_only
        state=(State.OCCUPIED if counts['measured_point_overlap'] else State.UNCERTAINTY_OVERLAP if conflicts else State.UNKNOWN if missing else
               State.BUDGET_EXHAUSTED if exhausted else State.FREE)
        reason=('v2_measured_slice_point_intersects_required_volume' if counts['measured_point_overlap'] else
                'v2_occupied_uncertainty_intersects_required_volume' if conflicts else
                'unobserved_new_3d_body_volume' if missing else
                'v2_required_volume_budget_exhausted' if exhausted else 'v2_required_body_volume_certified')
        blockers=[r for r in records if r['state'] not in ('CERTIFIED_FREE',)]
        # A pending piece is never silently dropped from the validity result.
        report=dict(valid=state==State.FREE,reason=reason,v2_state=state.value,
            assessment_complete=not exhausted,assessment_mode='complete_required_volume',
            unchecked_parts_not_classified=False,
            missing_xyz=np.asarray(missing,float).reshape(-1,3),occupied_xyz=np.asarray(hits,float).reshape(-1,3),
            map_revision=g.revision,evidence_revision=getattr(g,'evidence_revision',0),query_pose_se2=pose.tolist(),
            required_volume_audit=records[:int(self.settings.get('maximum_audit_records',512))],
            first_blocker=blockers[0] if blockers else None,refinement_counts=counts,
            coarse_overlap_only_count=coarse_only,proof_cache=self.proofs.stats(),
            query_wall_s=perf_counter()-began,evidence_evaluated_at_s=stamp,evidence_evaluated_budget_m=budget)
        # Successful coarse qualification may have changed the evidence key.
        self.context=(g.geometry_epoch,g.revision,getattr(g,'evidence_revision',0),g.time,g.pose_budget,
                      x.body.signature,self.proofs.contract(g),None if x.anchor is None else tuple(x.anchor))
        if not exhausted:
            self.reports[key]=report
            while len(self.reports)>int(self.settings.get('body_report_cache_entries',128)):self.reports.popitem(last=False)
        return report

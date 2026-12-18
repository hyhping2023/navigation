"""Small source-backed blocker records suitable for logs and local displays."""
import numpy as np


def part_record(grid,part,state,envelope=None,proof=None):
    vertices=part['vertices']
    result=dict(state=state,layer=part['layer'],cell_index=part['index'].tolist(),
        cell_bounds_m=[part['cell_low'].tolist(),part['cell_high'].tolist()],
        required_vertices_m=vertices.tolist(),required_z_m=[float(vertices[:,2].min()),float(vertices[:,2].max())],
        geometry_epoch=int(grid.geometry_epoch),map_revision=int(grid.revision),
        evidence_revision=int(getattr(grid,'evidence_revision',0)),source_time_s=float(grid.time))
    if envelope is not None:
        result['occupied_envelope']={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in envelope.items()}
    if proof is not None:result['free_proof']=proof
    return result

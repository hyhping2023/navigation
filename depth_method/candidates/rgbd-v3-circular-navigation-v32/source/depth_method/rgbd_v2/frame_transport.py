"""Bounded atomic local frame slots; source sequence is stored with the arrays."""
from pathlib import Path
import numpy as np


def publish_frame(folder, sequence, rgb, depth, slots=3):
    folder=Path(folder);name=f'frame_slot_{int(sequence)%slots}.npz';path=folder/name
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream,sequence=np.int64(sequence),rgb=np.asarray(rgb,np.uint8),depth=np.asarray(depth,np.float32))
    temporary.replace(path)
    return name


def read_frame(folder, source):
    name=source['frame_file']
    if Path(name).name!=name:raise ValueError('Frame transport path must be local')
    with np.load(Path(folder)/name) as values:
        if int(values['sequence'])!=int(source['sequence']):return None
        return values['rgb'].copy(),values['depth'].copy()

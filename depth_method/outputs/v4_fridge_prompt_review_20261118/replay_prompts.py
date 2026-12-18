"""Compare fridge text prompts on the archived v37 and v38 inputs."""

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
EVALUATIONS = ROOT / 'classroom_scene/evaluations'
SOURCE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v38/source'
PROMPTS = (
    'refrigerator', 'mini fridge', 'fridge', 'white fridge',
    'white refrigerator', 'white mini fridge', 'small white fridge',
    'small white refrigerator', 'small refrigerator', 'compact refrigerator',
    'mini refrigerator', 'countertop refrigerator', 'white countertop mini fridge',
    'refrigerator door', 'white refrigerator door',
)
REFINEMENT_PROMPTS = (
    'white mini refrigerator', 'white compact fridge', 'white compact refrigerator',
    'white dorm fridge', 'small white mini fridge', 'white tabletop fridge',
)
# The aligned MiniFridge bounds from each frozen evaluation's USD stage.
FRIDGE_CORNERS = np.asarray(list(itertools.product(
    [1.310000005364418, 1.789999994635582],
    [5.24855013936758, 5.75144986063242], [.851, 1.351])))


def read(path):
    return json.loads(path.read_text())


def case_folder(revision):
    return EVALUATIONS / f'kitchen20_sim62_transfer12_fridge_v{revision}_20261118_v1/runs/kitchen20_12'


def project_box(camera, width, height):
    matrix = np.asarray(camera['matrix'])
    local = (FRIDGE_CORNERS - matrix[3, :3]) @ matrix[:3, :3].T
    x, y, z = local.T
    z = -z
    sx = camera['horizontal_aperture'] / (2 * camera['focal_length'])
    sy = camera['vertical_aperture'] / (2 * camera['focal_length'])
    if any((plane <= 0).all() for plane in (z, z * sx - x, z * sx + x, z * sy - y, z * sy + y)):
        return 'outside', None
    if (z <= 0).any():
        return 'ambiguous', None
    u, v = (0.5 + x / z / (2 * sx)) * width, (0.5 - y / z / (2 * sy)) * height
    raw = np.array([np.floor(u.min()), np.floor(v.min()), np.ceil(u.max()), np.ceil(v.max())], dtype=int)
    box = np.clip(raw, 0, [width, height, width, height])
    if (box[2:] <= box[:2]).any():
        return 'outside', None
    if np.array_equal(raw, box):
        return 'full', box.tolist()
    if np.prod(box[2:] - box[:2]) < .35 * np.prod(raw[2:] - raw[:2]):
        return 'edge', box.tolist()
    return 'cropped', box.tolist()


def inputs():
    for revision, count in ((37, 133), (38, 150)):
        case = case_folder(revision)
        requests = [read(path) for path in sorted((case / 'inference').glob('*.receipt.json'))]
        requests = [row for row in requests if row['category'] == 'fridge']
        assert len(requests) == count
        cameras = [json.loads(line) for line in (case / 'camera_states_eval_only.jsonl').read_text().splitlines()]
        for request in requests:
            sequence = request['sequence']
            observation = cameras[sequence]
            assert observation['sequence'] == sequence and observation['time_s'] == request['time_s']
            label, box = project_box(observation['cameras']['RGB'], 1280, 720)
            yield dict(revision=revision, sequence=sequence, time_s=request['time_s'],
                       label=label, box=box, rgb=str((case / 'inference' / request['rgb_name']).relative_to(ROOT)),
                       archived_targets=request['targets'])


def measure(mask, score, box):
    y, x = np.nonzero(mask)
    found = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
    item = dict(score=round(float(score), 7), bbox=found, mask_pixels=len(x), correct=False)
    if box is not None:
        near = ((x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])).sum()
        area = (box[2] - box[0]) * (box[3] - box[1])
        item.update(inside_fraction=float(near / len(x)), box_coverage=float(near / area))
        item['correct'] = item['inside_fraction'] >= .75 and item['box_coverage'] >= .35
    return item


def replay(shard, total_shards, refine):
    sys.path[:0] = [str(SOURCE / 'depth_method'), str(SOURCE / 'our_method')]
    import torch
    from femto_dev.semantics import StationSAM
    from femto_dev.three_stage import load_three_stage

    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    config = load_three_stage()
    assert config['perception']['threshold'] == .45
    assert config['perception']['min_mask_pixels'] == 80
    model = StationSAM(config).model
    assigned = list(inputs())[shard::total_shards]
    prefix, prompts = ('refine', REFINEMENT_PROMPTS) if refine else ('shard', PROMPTS)
    with (OUTPUT / f'{prefix}_{shard}.jsonl').open('x') as stream:
        for item in assigned:
            before = time.perf_counter()
            image = Image.open(ROOT / item['rgb']).convert('RGB')
            assert image.size == (1280, 720)
            matches = {}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                state = model.processor.set_image(image)
                for prompt in prompts:
                    returned = model._decode(model.processor.set_text_prompt(prompt=prompt, state=state), (720, 1280))
                    matches[prompt] = [measure(obj['mask'], obj['score'], item['box']) for obj in returned]
            history = case_folder(item['revision']) / 'inference' / f'{item["sequence"]:06d}.response.npz'
            with np.load(history) as archived:
                item['archived'] = [measure(mask, score, item['box'])
                                    for mask, score in zip(archived['masks'], archived['scores'])]
            assert len(item['archived']) == item['archived_targets']
            item.update(prompts=matches, combined_wall_s=time.perf_counter() - before)
            stream.write(json.dumps(item) + '\n')
            stream.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('shard', type=int)
    parser.add_argument('total_shards', type=int)
    parser.add_argument('--refine', action='store_true')
    args = parser.parse_args()
    replay(args.shard, args.total_shards, args.refine)

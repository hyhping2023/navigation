"""Evaluate measured RTX exposures and retain inspectable RGB, depth and map evidence."""
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from femto_dev.navigation import NativeFrame
from femto_dev.semantics import StationSAM
from rgbd_v5.inventory import SharedFrameProcessor, survey, vocabulary
from rgbdnav.contracts import pose_matrix, transform
from .depth_display import color_depth
from .lift import Exposure, LiftProfile, LiftSample
from .perception import HeightAwareOdometry, HeightAwareSemanticMemory, LocalRayEvidence, measured_depth


def read(path):
    return json.loads(path.read_bytes())


def load_exposure(output, stem, config, profile, request):
    audit = read(output / f'{stem}.pose_audit.json')
    if not audit['passed']:
        raise RuntimeError(f'Robot render poses failed the audit at {stem}')
    with np.load(output / f'{stem}.response.npz') as data:
        rgb = data['rgb'][..., :3]
        depth = data['depth'].astype(np.float32)
    stamp = request['time_s']
    frame = NativeFrame(rgb, depth, stamp, stamp, stamp, request['sequence'])
    frame.validate(config)
    sample = LiftSample(stamp, request['lift_height_m'])
    feedback = request.get('lift_feedback')
    pair = tuple(LiftSample(**row) for row in feedback) if feedback is not None else (sample, sample)
    exposure = Exposure.from_feedback(frame, pair, pair, profile)
    if abs(exposure.depth_height_m - sample.height_m) > 1e-9:
        raise ValueError('Capture does not agree with measured lift feedback')
    frame = replace(frame, depth_m=measured_depth(frame, exposure, config))
    return frame, exposure, audit


def prepare_model(config, gpu):
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_device(gpu)
    config['development']['stage2_navigation']['target_centered_mode'] = True
    return StationSAM(config, f'cuda:{gpu}')


def save_panel(output, frame, grid, detection, title, camera):
    canvas = Image.new('RGB', (1320, 365), '#17212b')
    image = frame.rgb.copy()
    if detection is not None:
        mask = detection['mask']
        image[mask] = .55 * image[mask] + .45 * np.array([30, 245, 135])
    canvas.paste(Image.fromarray(image).resize((576, 324)), (0, 41))
    near, far = camera['depth_min_m'], camera['depth_max_m']
    color = color_depth(frame.depth_m, near, far)
    canvas.paste(Image.fromarray(color).resize((324, 324)), (580, 41))
    cells = np.zeros((*grid.hit.shape, 3), dtype=np.uint8)
    cells[:] = [27, 42, 55]
    cells[grid.free_evidence()] = [139, 167, 182]
    cells[grid.hit] = [242, 136, 78]
    robot = np.floor(-grid.origin / grid.resolution).astype(int)
    cells[robot[0]-1:robot[0]+2, robot[1]-1:robot[1]+2] = [75, 242, 145]
    canvas.paste(Image.fromarray(cells[::-1, ::-1]).resize((324, 324), Image.Resampling.NEAREST), (908, 41))
    draw = ImageDraw.Draw(canvas)
    for x, text in [(14, title), (590, f'Depth {near:.2f}–{far:.2f} m'), (918, 'Accumulated obstacle / ray evidence')]:
        draw.text((x, 14), text, fill='white')
    canvas.save(output)


def evaluate(output: Path, gpu: int):
    config = read(output / 'config.json')
    profile = LiftProfile.for_camera(config) if 'v6_lift_travel_m' in config['development'] else LiftProfile(.98, 1.28)
    camera = config['camera']
    model = prepare_model(config, gpu)
    slam = SimpleNamespace(source_pose=lambda _anchor, pose: pose)
    memory = HeightAwareSemanticMemory(config)
    corrected_odometry = HeightAwareOdometry(config)
    fixed_odometry = HeightAwareOdometry(config)
    grid = LocalRayEvidence([-2., -2.], .05, 120, (.041321, 1.335))
    rows = []
    measured_heights = []
    fixed_heights = []
    semantic_ids = []
    board_projections = []
    requests = sorted(output.glob('*.request.json'))
    feedback_frames = 0
    for file in requests:
        stem = file.name.removesuffix('.request.json')
        request = read(file)
        feedback_frames += 'lift_feedback' in request
        frame, exposure, audit = load_exposure(output, stem, config, profile, request)
        sequence, stamp, height = frame.sequence, frame.time_s, exposure.depth_height_m
        fixed = replace(exposure, depth_height_m=profile.low_m, rgb_height_m=profile.low_m)
        tracked = corrected_odometry.step(frame, exposure)
        tracked_fixed = fixed_odometry.step(frame, fixed)
        ray_start, hits = exposure.rays(frame, camera, tracked.pose, stride=2)
        if tracked.tracked:
            grid.integrate(ray_start, hits)
        candidate = None
        row = dict(sequence=sequence, time_s=stamp, ray_origin_m=ray_start.tolist(),
                   measured_height_m=height, valid_depth_pixels=int(np.isfinite(frame.depth_m).sum()),
                   tracked=tracked.tracked, reason=tracked.reason, estimated_pose=tracked.pose.tolist(),
                   fixed_tracked=tracked_fixed.tracked, fixed_reason=tracked_fixed.reason,
                   fixed_estimated_pose=tracked_fixed.pose.tolist(), audited_descendants=audit['checked_descendants'])
        if sequence % 10 == 0 or sequence == len(requests) - 1:
            detections = model.detect(frame, 'board')
            candidate = max(detections, key=lambda item: item['score'], default=None)
            row['sam_detections'] = len(detections)
            if candidate is not None and tracked.tracked:
                index, points = memory.merge_capture(frame, exposure, candidate['mask'], 'board',
                    float(candidate['score']), depth_pose=tracked.pose, rgb_pose=tracked.pose, anchor=0, slam=slam)
                row.update(board_depth_points=len(points), board_memory_id=index, board_score=float(candidate['score']))
                if index is not None:
                    semantic_ids.append(index)
                    height = float(np.median(points[:, 2]))
                    measured_heights.append(height)
                    fixed_heights.append(height - (exposure.depth_height_m - profile.low_m))
                    xy = transform(points, pose_matrix(tracked.pose))[:, :2]
                    center = np.median(xy, axis=0)
                    board_projections.append(center)
                    near_edge = float(np.quantile(xy[:, 0], .10))
                    row.update(board_z_m=height, fixed_board_z_m=fixed_heights[-1],
                               board_center_xy=center.tolist(), board_near_extent_p10_x_m=near_edge)
        save_panel(output / f'{stem}.jpg', frame, grid, candidate,
                   f'RGB / board SAM     {exposure.depth_height_m:.2f} m', camera)
        rows.append(row)
    if len(rows) < 3 or not measured_heights:
        raise RuntimeError('No usable lift sequence with metric board observations')
    poses = np.array([r['estimated_pose'] for r in rows])
    fixed_poses = np.array([r['fixed_estimated_pose'] for r in rows])
    initial = board_projections[0]
    near = [r['board_near_extent_p10_x_m'] for r in rows if 'board_near_extent_p10_x_m' in r]
    result = dict(scope='RTX lift pose sequence with a stationary base and no physical navigation',
                  exposures=len(rows), sam_requests=sum('sam_detections' in r for r in rows),
                  physical_feedback_frames=feedback_frames, geometry_scope='local ray and point evidence',
                  height_bounds_m=[profile.low_m, profile.high_m], max_nominal_lift_velocity_m_s=profile.speed_m_s,
                  tracked_frames=sum(r['tracked'] for r in rows), fixed_tracked_frames=sum(r['fixed_tracked'] for r in rows),
                  max_base_xy_displacement_m=float(np.linalg.norm(poses[:, :2], axis=1).max()),
                  max_base_yaw_deg=float(np.degrees(np.abs(poses[:, 2]).max())),
                  max_fixed_base_xy_displacement_m=float(np.linalg.norm(fixed_poses[:, :2], axis=1).max()),
                  same_instance_across_key_heights=len(semantic_ids) >= 3 and len(set(semantic_ids)) == 1,
                  board_height_spread_m=float(np.ptp(measured_heights)),
                  fixed_board_height_spread_m=float(np.ptp(fixed_heights)),
                  board_near_extent_spread_m=float(np.ptp(near)),
                  board_center_shift_m=float(np.linalg.norm(np.array(board_projections) - initial, axis=1).max()),
                  hit_cells=int(grid.hit.sum()), ray_only_cells=int(grid.free_evidence().sum()), frames=rows)
    (output / 'lift_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'frames'}, indent=2))


def approach(output, config, profile, gpu, path, take, request_at, period, *,
             changes=None, recorded_odometry=None):
    """Follow archived base poses and drive height from newly rendered observations."""
    model = prepare_model(config, gpu)
    inventory_config = vocabulary()
    survey_period = inventory_config['period_s']
    shared = SharedFrameProcessor(model.model.processor)
    model.model.processor = shared
    memory = HeightAwareSemanticMemory(config)
    target_track = HeightAwareSemanticMemory(config)
    odometry = HeightAwareOdometry(config) if recorded_odometry is None else None
    slam = SimpleNamespace(source_pose=lambda _anchor, pose: pose)
    grid = LocalRayEvidence([-2., -2.], .05, 120, (.041321, 1.335))
    last_survey = -math.inf
    surveys = []
    goals = changes or [(path[0]['sequence'], 'board')]
    leg = -1
    handovers = []
    height = profile.high_m
    instance = None
    rows = []
    for sequence, base_pose in enumerate(path):
        if leg + 1 < len(goals) and base_pose['sequence'] >= goals[leg + 1][0]:
            leg += 1
            category = goals[leg][1]
            instance = None
            prior = [obj for obj in memory.snapshot(slam) if obj['label'] == category]
            handovers.append(dict(leg=leg, category=category, sequence=sequence,
                                  time_s=sequence * period, prior_candidates=prior))
        request = request_at(base_pose, sequence, height)
        stem = take(request)
        frame, exposure, audit = load_exposure(output, stem, config, profile, request)
        if recorded_odometry is None:
            tracking = odometry.step(frame, exposure)
        else:
            estimate, tracked = recorded_odometry[base_pose['sequence']]
            tracking = SimpleNamespace(pose=np.asarray(estimate), tracked=tracked,
                                       reason='recorded_v5_sensor_estimate')
        row = dict(sequence=sequence, time_s=frame.time_s, replay_source=base_pose['sequence'],
                   leg=leg, category=category,
                   measured_height_m=height, tracked=tracking.tracked, reason=tracking.reason,
                   estimated_pose=tracking.pose.tolist(), audited_descendants=audit['checked_descendants'])
        target = None
        detections = None
        if sequence % round(2. / period) == 0:
            detections = model.detect(frame, category)
            row['sam_detections'] = len(detections)
            candidate = max(detections, key=lambda item: item['score'], default=None)
            if tracking.tracked and candidate is not None:
                index, points = target_track.merge_capture(frame, exposure, candidate['mask'], category,
                    float(candidate['score']), depth_pose=tracking.pose, rgb_pose=tracking.pose, anchor=0, slam=slam)
                row.update(new_instance=index, target_depth_points=len(points))
                if category == 'board':
                    row['board_depth_points'] = len(points)
                if instance is None:
                    instance = index
        if instance is not None:
            sight = target_track.entries[instance]
            _, _, center = sight.resolve(slam)
            camera_xy = (pose_matrix(tracking.pose) @ exposure.depth_to_base(config['camera']))[:2, 3]
            target = (float(np.linalg.norm(center - camera_xy)), float(sight.point[2]))
            row.update(target_range_m=target[0], target_z_m=target[1], target_source_sequence=sight.sequence)
        height = profile.next_height(height, period, target=target, hold=not tracking.tracked)
        row['next_height_m'] = height
        if tracking.tracked:
            ray_start, hits = exposure.rays(frame, config['camera'], tracking.pose, stride=4)
            grid.integrate(ray_start, hits)
            if frame.time_s - last_survey >= survey_period - 1e-8:
                engine = model.model
                if detections is None:
                    with engine.torch.inference_mode(), engine.torch.autocast('cuda', dtype=engine.torch.bfloat16):
                        shared.set_image(Image.fromarray(frame.rgb))
                items = survey(engine, frame.rgb, category if detections is not None else None,
                               detections or (), inventory_config['prompts'], shared.state)
                accepted = memory.observe_survey(frame, exposure, items, depth_pose=tracking.pose,
                                                 rgb_pose=tracking.pose, anchor=0, slam=slam)
                surveys.append(dict(sequence=frame.sequence, time_s=frame.time_s,
                                    camera_height_m=exposure.rgb_height_m, masks=len(items),
                                    accepted=accepted, objects=memory.snapshot(slam)))
                if changes:
                    show_survey(output, stem, frame.rgb, items)
                last_survey = frame.time_s
        shared.state = None
        rows.append(row)
    objects = memory.snapshot(slam)
    semantic = dict(frame='run_local_map', survey_period_s=survey_period,
                    prompts=inventory_config['prompts'], objects=objects, surveys=surveys)
    (output / 'semantic_memory.json').write_text(json.dumps(semantic, indent=2) + '\n')
    np.savez_compressed(output / 'semantic_map.npz', origin_xy_m=grid.origin,
                        resolution_m=grid.resolution, hit=grid.hit, ray_only=grid.free_evidence(),
                        v5_semantic_objects_json=np.array(json.dumps(objects)))
    result = dict(scope='new RTX captures with a feedback-controlled lift on a replayed base trajectory',
                  localization_source='v6_rgbd' if recorded_odometry is None else 'recorded_v5_sensor_estimate',
                  frames=len(rows), tracked_frames=sum(r['tracked'] for r in rows),
                  sam_requests=sum('sam_detections' in r for r in rows),
                  start_height_m=rows[0]['measured_height_m'], final_height_m=rows[-1]['measured_height_m'],
                  valid_target_frames=sum('target_range_m' in r for r in rows),
                  inventory_surveys=memory.surveys,
                  remembered_objects=len(objects),
                  maximum_lift_rate_m_s=max(abs(r['next_height_m'] - r['measured_height_m']) for r in rows) / period,
                  navigation_runs=0, handovers=handovers, observations=rows)
    (output / 'approach_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'observations'}, indent=2))


def show_survey(output, stem, rgb, items):
    """Save a view of measured masks for the transfer report."""
    preview = rgb.copy()
    colors = [(100, 232, 194), (255, 183, 94), (149, 176, 250), (240, 144, 180)]
    for index, item in enumerate(items):
        mask = item['mask']
        preview[mask] = .55 * preview[mask] + .45 * np.asarray(colors[index % len(colors)])
    Image.fromarray(preview).resize((448, 252), Image.Resampling.LANCZOS).save(output / f'{stem}.survey.jpg')

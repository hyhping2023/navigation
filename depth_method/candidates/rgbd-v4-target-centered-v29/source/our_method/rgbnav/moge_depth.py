"""Pinned MoGe-2 metric Z depth for the RGB-only V6.2 policy."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fixed_fov(camera):
    """MoGe's FOV interface represents a centered, square-pixel pinhole camera."""
    from .geometry import camera_intrinsics
    K = camera_intrinsics(camera)
    width, height = int(camera['width']), int(camera['height'])
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0
            or not np.allclose(K[2], [0, 0, 1]) or abs(K[0, 1])+abs(K[1, 0]) > 1e-8
            or not np.allclose([K[0, 2], K[1, 2]], [width/2, height/2], atol=1e-4)
            or not np.isclose(K[0, 0], K[1, 1], rtol=1e-5)):
        raise ValueError('MoGe FOV adapter requires a centered square-pixel pinhole K; rectify other cameras first')
    return math.degrees(2*math.atan(width/(2*float(K[0, 0]))))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


class MoGe2Depth:
    def __init__(self, config, device):
        import torch
        params = config['geometry']
        self.fov = fixed_fov(config['camera'])
        self.shape = (int(config['camera']['height']), int(config['camera']['width']), 3)
        self.tokens = params['depth_num_tokens']
        if type(self.tokens) is not int or self.tokens < 1:
            raise ValueError('depth_num_tokens must be a positive integer')
        if params.get('depth_precision') != 'fp16_autocast':
            raise ValueError('The frozen V6.2 adapter requires fp16_autocast')
        weights = ROOT / params['depth_weights']
        receipt_path = ROOT / params['depth_asset_receipt']
        receipt = json.loads(receipt_path.read_text())
        if receipt['repository'] != params['depth_model'] or receipt['revision'] != params['depth_revision']:
            raise RuntimeError('MoGe checkpoint repository/revision mismatch')
        expected = receipt['files']['model.pt']['sha256']
        if expected != params['depth_weights_sha256'] or digest(weights) != expected:
            raise RuntimeError('MoGe checkpoint checksum mismatch')
        for name, source in receipt['production_code'].items():
            directory = ROOT / 'third_party' / name
            for relative, expected_hash in source['files'].items():
                if digest(directory/relative) != expected_hash:
                    raise RuntimeError('MoGe dependency source changed: '+name+'/'+relative)
            sys.path.insert(0, str(directory))
        from moge.model.v2 import MoGeModel
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        self.model = MoGeModel(**checkpoint['model_config'])
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.model.to(device).eval()
        self.torch, self.device = torch, torch.device(device)
        self.receipt = dict(provider='moge2', repository=receipt['repository'], revision=receipt['revision'],
            weights_sha256=receipt['files']['model.pt']['sha256'], asset_receipt_sha256=digest(receipt_path),
            source_commits={k: v['commit'] for k, v in receipt['production_code'].items()},
            strict_weights_loaded=True, num_tokens=self.tokens, fov_input_deg=self.fov,
            precision='FP16 autocast; official FP32 final projection',
            output='optical-axis Z in meters; original RGB resolution', valid_mask_applied=True,
            runtime_sensor_depth=False, runtime_simulator_pose=False)

    def predict(self, rgb):
        if rgb.shape != self.shape or rgb.dtype != np.uint8:
            raise ValueError('RGB shape/dtype differs from the calibrated MoGe input')
        with self.torch.inference_mode():
            image = self.torch.from_numpy(np.array(rgb, copy=True)).to(self.device, dtype=self.torch.float32).permute(2, 0, 1)/255.
            output = self.model.infer(image, num_tokens=self.tokens, fov_x=self.fov, use_fp16=True)
            depth = output['depth'].float().cpu().numpy().copy()
        if depth.shape != self.shape[:2]:
            raise RuntimeError('MoGe returned an unexpected depth shape')
        # Rejected pixels remain unknown; no hole filling or benchmark scale fitting.
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        return depth

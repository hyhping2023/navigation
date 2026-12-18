"""Spatial reconstruction for small navigation RGB images with dense scene geometry."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


SPATIAL_CAPTURE_QUALITY = {
    'rgb_render_scale': 4,
    'rgb_antialiasing': 'none',
    'overview_antialiasing': 'dlss',
    'dlss_mode': 'quality',
    'samples_per_pixel': 4,
    'rt_subframes': 8,
    'rgb_downsample': 'box',
    'rgb_reconstruction_sigma_px': 0.6,
}


def reconstruct_rgb(rgb: np.ndarray, profile: dict, output_wh: tuple[int, int] = (640, 480)) -> Image.Image:
    """Integrate high-resolution pixels and suppress near-Nyquist reconstruction artifacts.

    This is an explicit spatial antialiasing filter, not a calibrated camera PSF.
    It does not mix adjacent frames. Depth uses its separate native render product.
    """
    width, height = output_wh
    scale = int(profile.get('rgb_render_scale', 1))
    expected = (height * scale, width * scale)
    if rgb.ndim != 3 or rgb.shape[:2] != expected or rgb.shape[2] < 3:
        raise ValueError(f'Expected RGB size {expected}, got {rgb.shape}')
    image = Image.fromarray(rgb[..., :3].astype(np.uint8))
    if scale > 1:
        filters = {'box': Image.Resampling.BOX, 'lanczos': Image.Resampling.LANCZOS}
        image = image.resize(output_wh, filters[profile.get('rgb_downsample', 'box')])
    sigma = float(profile.get('rgb_reconstruction_sigma_px', 0))
    if sigma < 0:
        raise ValueError('Reconstruction sigma must be nonnegative')
    if sigma:
        image = image.filter(ImageFilter.GaussianBlur(sigma))
    return image

"""Aggregate final display cells without changing native maps or scores."""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / 'depth_method/outputs/femto_full36_20261029_preflight_v1'
NATIVE = ROOT / 'depth_method/outputs/femto_full36_native_20261029_v1'
REPORT = ROOT / 'depth_method/outputs/femto_full36_review_20261029_v1'
RULE = '2x2_any_occupied_all_free; original_5cm_map_unchanged'


def patch_ready():
    archive = PRE / 'presentation_before_grid_aggregation'
    archive.mkdir(exist_ok=True)
    changes = []
    receipt = PRE / 'html_grid_aggregation_receipt.json'
    if receipt.exists():
        changes = json.loads(receipt.read_text())['changes']
    verified = []
    for metadata in sorted((REPORT / 'media').glob('*/media.json')):
        data = json.loads(metadata.read_text())
        source = max((NATIVE / data['case'] / 'maps').glob('*.npz'))
        with np.load(source) as m:
            def blocks(a):
                nx, ny = a.shape
                return a.reshape(nx // 2, 2, ny // 2, 2)
            hit = blocks(m['occupied_2d']).any(axis=(1, 3))
            free = blocks(m['full_height_free']).all(axis=(1, 3))
            seen = blocks(m['observed_height_fraction'] > 0).any(axis=(1, 3))
            cells = np.zeros(hit.shape, np.uint8)
            cells[seen] = 1
            cells[free] = 2
            cells[hit] = 3
        encoded = base64.b64encode(cells.tobytes()).decode()
        display = data['estimated_map']
        if display.get('display_aggregation') != RULE or display['cells_b64'] != encoded:
            before = hashlib.sha256(metadata.read_bytes()).hexdigest()
            old = archive / (data['case'] + '.json')
            if not old.exists():
                shutil.copy2(metadata, old)
            display['cells_b64'] = encoded
            display['display_aggregation'] = RULE
            metadata.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            changes.append(dict(case=data['case'], before_sha256=before,
                                after_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest()))
        verified.append(data['case'])
    receipt.write_text(json.dumps(dict(
        scope='HTML_display_only; conservative_10cm_aggregation_from_original_5cm_columns',
        rule=RULE, cases_verified=verified, changes=changes,
        native_map_or_policy_or_score_changed=False,
        original_intermediate_presentation_metadata_preserved=True), indent=2) + '\n')
    return len(verified)


if __name__ == '__main__':
    print(patch_ready())

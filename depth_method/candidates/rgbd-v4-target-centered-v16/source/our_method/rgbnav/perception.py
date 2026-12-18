"""Current-frame SAM 3.1 segmentation and causal target association.

Uses the actual tri-head detector from the 3.1 multiplex checkpoint. The video
tracker is deliberately not constructed: a preloaded video can expose future
observations. Close-up visual prompts project an earlier classified mask onto
the current measured facade; their output tracks identity without classifying
a new object. These masks cannot update the target's 3-D center or seed.
"""
from pathlib import Path
import json
import numpy as np


def associate_front_regions(target, regions):
    """Image association only; depth/plane association follows in object_front."""
    mask = target['mask']; rows, cols = np.nonzero(mask)
    if not len(rows):
        return []
    left, right = int(cols.min()), int(cols.max())+1
    top, bottom = int(rows.min()), int(rows.max())+1
    width = right-left
    attached = []
    direct = []
    for region in regions:
        support = np.asarray(region['mask'], bool)
        if support.shape != mask.shape:
            continue
        if region['kind'] == 'object_front':
            overlap = int((support & mask).sum())
            if overlap >= .4*support.sum() and overlap >= .08*mask.sum():
                direct.append(region)
        elif region['kind'] == 'support_facade':
            # Exclude neighbouring cabinets and the wall above the target.
            cropped = np.zeros_like(support)
            x0, x1 = max(0, left-int(width*.2)), min(mask.shape[1], right+int(width*.2))
            y0 = int(top+(bottom-top)*.45)
            cropped[y0:, x0:x1] = support[y0:, x0:x1]
            if cropped.sum() >= 80:
                attached.append(dict(region, mask=cropped))
    if direct:
        # Both refrigerator doors may be separate detections. Retain their
        # shared full width instead of choosing an arbitrary single door.
        attached.append(dict(kind='object_front', prompt=direct[0]['prompt'],
            score=max(r['score'] for r in direct), mask=np.logical_or.reduce([r['mask'] for r in direct])))
    return attached


class SAM31:
    def __init__(self, config, device="cuda:0"):
        import torch
        from sam3 import model_builder as b
        from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
        from sam3.model.vl_combiner import SAM3VLBackboneTri
        from sam3.model.sam3_image_processor import Sam3Processor

        self.torch, self.device, self.config = torch, device, config
        source = Path(__file__).parents[1] / "third_party/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        backbone = SAM3VLBackboneTri(
            scalp=0, visual=b._create_multiplex_tri_backbone(use_fa3=False, use_rope_real=False),
            text=b._create_text_encoder(str(source)))
        self.model = Sam3MultiplexDetector(
            num_feature_levels=1, backbone=backbone,
            transformer=b._create_sam3_transformer(use_fa3=False),
            segmentation_head=b._create_segmentation_head(use_fa3=False),
            semantic_segmentation_head=None, input_geometry_encoder=b._create_geometry_encoder(),
            use_early_fusion=True, use_dot_prod_scoring=True,
            dot_prod_scoring=b._create_dot_product_scoring(),
            supervise_joint_box_scores=True, is_multiplex=True)
        checkpoint = Path(__file__).parent / "weights/sam3.1/sam3.1_multiplex.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if "model" in state:
            state = state["model"]
        detector = {k[len("detector."):]: v for k, v in state.items() if k.startswith("detector.")}
        if not detector:
            raise RuntimeError("Expected SAM 3.1 merged checkpoint with detector.* tensors")
        # Fail closed: random/missing detector weights cannot produce a passing test.
        self.model.load_state_dict(detector, strict=True)
        self.model.to(device).eval()
        self.processor = Sam3Processor(self.model, device=device,
                                       confidence_threshold=config["perception"]["threshold"])
        self.receipt = {"model": config["perception"]["model"], "revision": config["perception"]["revision"],
                        "detector_tensors_loaded": len(detector), "strict_load": True,
                        "temporal_mode": "current_frame_detection_and_causal_projected_visual_tracking",
                        "future_frames_used": False}
        print(json.dumps(self.receipt), flush=True)

    def detect_tracked(self,rgb,category,hint):
        return self.detect(rgb,category,tracking_hint=hint)

    def detect(self, rgb, category, tracking_hint=None):
        from PIL import Image
        prompt = {"fridge": "refrigerator", "stove": "stovetop"}.get(category, category)
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(rgb))
            output = self.processor.set_text_prompt(state=state, prompt=prompt)
            # Copy current target tensors before replacing the text prompt.
            targets = self._decode(output, rgb.shape[:2])
            regions = []
            settings = self.config.get('front_alignment', {})
            if targets and settings.get('enabled', False):
                for specification in settings['surface_prompts'].get(category, []):
                    output = self.processor.set_text_prompt(state=state, prompt=specification['prompt'])
                    for region in self._decode(output, rgb.shape[:2]):
                        regions.append(dict(region, **specification))
            if not targets and tracking_hint is not None:
                from .visual_tracking import associated_visual_tracks
                self.processor.reset_all_prompts(state)
                output=self.processor.add_geometric_prompt(tracking_hint['box'],True,state)
                targets=associated_visual_tracks(self._decode(output,rgb.shape[:2]),tracking_hint,category,
                    minimum_score=self.config.get('axis_docking',{}).get('tracking_min_score',.7),
                    minimum_pixels=self.config['perception']['min_mask_pixels'],
                    allow_extent_growth=self.config.get('visual_tracking_extent',{}).get('enabled',False))
        for target in targets:
            target.update(category=category, front_regions=associate_front_regions(target, regions))
        return targets

    def _decode(self, output, shape):
        masks = output['masks'].detach().cpu().numpy().reshape(-1, *shape).astype(bool)
        scores = output['scores'].detach().float().cpu().numpy().reshape(-1)
        return [dict(mask=mask, score=float(score)) for mask, score in zip(masks, scores)
            if mask.sum() >= self.config['perception']['min_mask_pixels']]

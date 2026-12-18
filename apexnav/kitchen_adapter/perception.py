"""Pretrained GroundingDINO + MobileSAM + BLIP-2, preserving ApexNav's roles."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from .contracts import Detection
from .assets import model_directory


class Perception:
    def __init__(self, config: dict, device: str):
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Blip2ForImageTextRetrieval
        self.config, self.device, self.torch = config, device, torch
        params = config["perception"]
        detector_path = str(model_directory(params["detector"], params["detector_revision"]))
        itm_path = str(model_directory(params["itm"], params["itm_revision"]))
        self.detector_processor = AutoProcessor.from_pretrained(detector_path, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            detector_path, local_files_only=True).to(device).eval()
        self.itm_processor = AutoProcessor.from_pretrained(itm_path, local_files_only=True)
        self.itm = Blip2ForImageTextRetrieval.from_pretrained(
            itm_path, local_files_only=True).to(device).eval()
        mobile_sam = Path(__file__).resolve().parents[1] / "third_party/MobileSAM"
        sys.path.insert(0, str(mobile_sam))
        from mobile_sam import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_t"](checkpoint=str(mobile_sam / "weights/mobile_sam.pt"))
        self.segmentor = SamPredictor(sam.to(device).eval())

    def step(self, rgb: np.ndarray, category: str) -> tuple[list[Detection], float]:
        params = self.config["perception"]
        target = self.config["categories"][category]
        vocabulary = [(name, 0) for name in target["names"]]
        vocabulary += [(name, i+1) for i, name in enumerate(target["similar"])]
        text = " . ".join(name for name, _ in vocabulary) + " ."
        inputs = self.detector_processor(images=rgb, text=text, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.detector(**inputs)
            detected = self.detector_processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=params["detector_threshold"],
                text_threshold=params["text_threshold"], target_sizes=[rgb.shape[:2]])[0]
        self.segmentor.set_image(rgb)
        results = []
        # Higher scores get the limited segmentation budget; duplicate aliases are suppressed.
        accepted_boxes = []
        for index in detected["scores"].argsort(descending=True).tolist():
            phrase = detected["text_labels"][index].strip(" .").lower()
            matches = [(len(name), label, name) for name, label in vocabulary if name in phrase]
            if not matches:
                continue
            _, label, name = max(matches)
            box = detected["boxes"][index].detach().cpu().numpy()
            if any(old_label == label and box_iou(box, old_box) > .6 for old_label, old_box in accepted_boxes):
                continue
            mask, _, _ = self.segmentor.predict(box=box, multimask_output=False)
            mask = mask[0].astype(bool)
            if int(mask.sum()) < params["min_mask_pixels"]:
                continue
            results.append(Detection(label, float(detected["scores"][index]), name, mask))
            accepted_boxes.append((label, box))
            if len(results) >= params["max_detections"]:
                break
        prompt = f"Seems there is a {target['names'][0]} or a kitchen ahead."
        inputs = self.itm_processor(images=rgb, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.itm(**inputs, use_image_text_matching_head=False)
        # HF's retrieval head outputs max query/text cosine, matching the role
        # of LAVIS match_head='itc'; no softmax or unrelated CLIP replacement.
        cosine = float(output.logits_per_image.float().max().cpu())
        return results, cosine


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    overlap = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    area = np.maximum(0, a[2:]-a[:2]).prod()+np.maximum(0, b[2:]-b[:2]).prod()-overlap
    return float(overlap/max(float(area), 1e-9))

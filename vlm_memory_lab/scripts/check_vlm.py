"""Stationary single/multiple-image VLM interface probe. Never executes actions."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer


def tensor(image: Image.Image) -> torch.Tensor:
    image = ImageOps.pad(image.convert("RGB"), (448, 448), method=Image.Resampling.BICUBIC)
    value = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    return (value - mean) / std


def parse(text: str) -> dict:
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    value = json.loads(text)
    if not isinstance(value, dict) or value.get("skill") not in {"observe", "stop"}:
        raise ValueError("Expected a non-motion skill in this stationary interface probe")
    if not isinstance(value.get("visible_objects"), list):
        raise ValueError("visible_objects must be a list")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        raise RuntimeError("Use a new output directory")
    out.mkdir(parents=True)
    receipt = json.loads((args.model_dir / "recovery_receipt.json").read_text())
    if receipt["status"] != "recovered":
        raise RuntimeError("Requires upstream-verified recovered model")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "loading",
              "scope": "stationary_VLM_interface_not_navigation_or_arrival_acceptance",
              "model_dir": str(args.model_dir.resolve()), "repository_revision": receipt["revision"],
              "source_image": str(args.image.resolve()),
              "source_image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
              "packages": {p: metadata.version(p) for p in ["torch", "transformers", "tokenizers", "safetensors"]},
              "device_name": torch.cuda.get_device_name(0), "probes": [],
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "attempted_inference_calls": 0, "completed_inference_calls": 0,
              "actions_executed": 0, "navigation_runs": 0, "training_runs": 0}
    start = time.perf_counter()

    def save():
        report["wall_seconds"] = time.perf_counter() - start
        (out / "vlm_interface.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    save()
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        report["initial_gpu_free_bytes"] = free_bytes
        if free_bytes < 16 * 1024**3:
            raise RuntimeError("Insufficient free GPU memory; refusing to disturb existing workloads")
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True,
                                          torch_dtype=torch.bfloat16, use_flash_attn=False,
                                          low_cpu_mem_usage=True).eval().to("cuda:0")
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - start
        image = Image.open(args.image).convert("RGB")
        crop = image.crop((0, 0, image.width // 3, image.height))
        crop.save(out / "same_frame_left_crop.png")
        instruction = ('This is a stationary simulator interface test; do not command movement. '
                       'Briefly identify visible objects, using unknown if uncertain. '
                       'Return only one JSON object with keys "visible_objects" (array of short strings), '
                       '"skill" ("observe" or "stop"), and "reason" (short string). '
                       'Do not output analysis, thinking, Markdown or any other text.')
        probes = [("single_image", [image], "<image>\n" + instruction),
                  ("two_images_same_frame_crop", [image, crop],
                   'Image-1: <image>\nImage-2: <image>\n'
                   'Image-2 is a left crop of Image-1, not a historical observation. ' + instruction)]
        for name, images, prompt in probes:
            pixels = torch.stack([tensor(i) for i in images]).to(device="cuda:0", dtype=torch.bfloat16)
            before = time.perf_counter()
            report["attempted_inference_calls"] += 1
            save()
            with torch.inference_mode():
                response = model.chat(tokenizer, pixels, prompt,
                                      {"max_new_tokens": 192, "do_sample": False},
                                      num_patches_list=[1] * len(images))
            torch.cuda.synchronize()
            report["completed_inference_calls"] += 1
            item = {"name": name, "image_count": len(images), "prompt": prompt,
                    "raw_response": response, "seconds": time.perf_counter() - before}
            try:
                item["parsed"] = parse(response)
                item["schema_passed"] = True
            except Exception as exc:
                item.update(schema_passed=False, parse_error=f"{type(exc).__name__}: {exc}")
            report["probes"].append(item)
            save()
        report["status"] = "passed" if all(x["schema_passed"] for x in report["probes"]) else "failed_schema"
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["limits"] = ["Two images are a same-frame full image and crop, not a memory reasoning test.",
                           "No action was sent to the simulator; no target arrival or navigation was evaluated.",
                           "A schema-valid object description is not an independently scored semantic accuracy result."]
        save()
        print(json.dumps({"status": report["status"], "probe_schema": [p["schema_passed"] for p in report["probes"]]}), flush=True)
        return 0 if report["status"] == "passed" else 2
    except Exception:
        report.update(status="runtime_error", error=traceback.format_exc())
        save()
        print(report["error"], flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

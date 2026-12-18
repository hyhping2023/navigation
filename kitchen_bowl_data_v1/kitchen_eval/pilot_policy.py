"""Serve a single-view pretrained VLM skill selector on loopback.

Run in the vlm-validation environment with CUDA_VISIBLE_DEVICES set to the
assigned GPU UUID. The service reads one live JPEG per decision. Its JSONL
log records the RGB digest, exact prompt, scores and sampled response.
"""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import string
import time
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import AutoModel, AutoTokenizer, LogitsProcessor, LogitsProcessorList


SKILLS = {
    "reach_handle": "approach the refrigerator door handle",
    "grip": "close the active gripper at its current position",
    "pull": "swing the refrigerator door open while grasping its handle",
    "reach_shelf": "use the left hand to reach toward the right-side tomato on the refrigerator shelf",
    "lift": "lift a grasped object and clear the shelf front",
    "release": "open the active gripper at its current position",
    "retract": "draw the arm back toward its starting configuration",
    "wait": "hold the current posture",
    "close_door": "approach the open door handle with an empty hand, close the door and release",
    "place_table": "position the held object on a clear patch of Table A",
    "place_shelf": "position the held object on the refrigerator shelf",
    "reach_bowl": "use the left gripper to approach the small bowl rim on the stack",
}
FRIDGE_ACTIONS = [skill for skill in SKILLS if skill != "reach_bowl"]
TEMPERATURE = 0.8
DEFAULT_MODEL = "/workspace/navigation/vlm_memory_lab/weights/InternVL3_5-4B-481f6e3-v3"
QWEN_MODEL = "/workspace/navigation/Qwen-Drive-1.0-4B"
QWEN_SHA256 = "b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc"
REVISION = "481f6e32467eab4e922ccd7fd6cf420441a62331"
MODEL_NAME = "OpenGVLab/InternVL3_5-4B"
MAX_BODY = 8 * 1024 * 1024


class ChoiceScores(LogitsProcessor):
    """Keep one output token per skill. Capture the same distribution used for sampling."""

    def __init__(self, ids):
        self.ids = ids
        self.probabilities = None

    def __call__(self, input_ids, scores):
        selected = scores[:, self.ids]
        self.probabilities = (selected.float() / TEMPERATURE).softmax(-1)[0].tolist()
        masked = torch.full_like(scores, float("-inf"))
        masked[:, self.ids] = selected
        return masked


def observation(request):
    for field in ("instruction", "rgb", "seed", "joints", "step", "previous"):
        if field not in request:
            raise ValueError(f"Missing {field}")
    instruction = request["instruction"]
    if not isinstance(instruction, str) or not 0 < len(instruction.strip()) <= 4096:
        raise ValueError("Invalid instruction")
    seed = request["seed"]
    step = request["step"]
    if type(seed) is not int or not 0 <= seed < 2**63 or type(step) is not int or step < 0:
        raise ValueError("Expected a nonnegative integer seed and step")
    previous = request["previous"]
    if previous is not None and previous not in SKILLS:
        raise ValueError("Unknown previous action")
    allowed = request.get("allowed_actions", FRIDGE_ACTIONS)
    if (not isinstance(allowed, list) or not allowed or any(action not in SKILLS for action in allowed)
            or len(allowed) != len(set(allowed))):
        raise ValueError("Expected a nonempty subset of unique known skills")
    joints = request["joints"]
    if not isinstance(joints, dict) or len(joints) > 256 or not all(
        len(k) <= 128 and type(v) in (int, float) and math.isfinite(v)
        for k, v in joints.items()
    ):
        raise ValueError("Invalid joints")
    jpeg = base64.b64decode(request["rgb"], validate=True)
    with Image.open(io.BytesIO(jpeg)) as source:
        if source.format != "JPEG" or source.width * source.height > 8000000:
            raise ValueError("Expected a JPEG of at most 8 megapixels")
        rgb = source.convert("RGB")
    return rgb, hashlib.sha256(jpeg).hexdigest()


def prompt_for(request, options):
    choices = "\n".join(f"{letter}. {action} = {SKILLS[action]}" for letter, action in options.items())
    joints = {name: round(value, 4) for name, value in sorted(request["joints"].items())}
    return (
        "You are controlling the arms of a stationary kitchen robot. "
        "The image is the current head-camera view. Select the single next available skill "
        "that will best advance the user's task from the current observation. "
        "Use wait if the task is complete.\n"
        f"Task: {request['instruction']}\n"
        f"Decision: {request['step']}. Previously commanded skill: {request['previous']}.\n"
        f"Joint positions: {json.dumps(joints, separators=(',', ':'))}\n"
        f"Available skills:\n{choices}\nRespond with one capital letter."
    )


class Policy:
    def __init__(self, model_dir, backend):
        self.backend = backend
        if backend == "internvl":
            receipt = json.loads((model_dir / "recovery_receipt.json").read_text())
            if (receipt["status"], receipt["repository"], receipt["revision"]) != ("recovered", MODEL_NAME, REVISION):
                raise ValueError("Unexpected checkpoint recovery receipt")
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
            self.model = AutoModel.from_pretrained(
                model_dir, trust_remote_code=True, local_files_only=True,
                torch_dtype=torch.bfloat16, use_flash_attn=False, low_cpu_mem_usage=True,
            ).eval().to("cuda:0")
            provenance = {
                "policy": "InternVL3.5-4B zero-shot VLM skill selector",
                "model": MODEL_NAME, "revision": REVISION,
                "vision": "one full-frame 448x448 RGB tile, bicubic, ImageNet normalization",
            }
        else:
            from qwen_drive import QwenDriveForPlanning

            with (model_dir / "model.safetensors").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != QWEN_SHA256:
                raise ValueError("Unexpected Qwen-Drive VLM weights")
            self.model = QwenDriveForPlanning.from_pretrained(
                model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            ).eval().to("cuda:0")
            self.tokenizer = self.model.processor.tokenizer
            provenance = {
                "policy": "Qwen-Drive-1.0-4B VQA zero-shot VLM skill selector",
                "model": "Qwen-Drive-1.0-4B (VQA)",
                "revision": "sha256:" + digest, "vision": "one RGB frame, native encode_vqa processor",
            }
        tokens = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in string.ascii_uppercase[:len(SKILLS)]]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(tokens):
            raise ValueError("Expected unique single-token option letters")
        self.token_ids = [t[0] for t in tokens]
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        self.identity = {
            **provenance, "checkpoint": str(model_dir), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "precision": "bfloat16",
            "selection": "one sampled option token", "temperature": TEMPERATURE, "actions": SKILLS,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }

    @torch.inference_mode()
    def act(self, request, rgb, image_hash):
        start = time.monotonic()
        allowed = request.get("allowed_actions", FRIDGE_ACTIONS)
        options = dict(zip(string.ascii_uppercase, allowed))
        prompt = prompt_for(request, options)
        scores = ChoiceScores(self.token_ids[:len(allowed)])
        torch.manual_seed(request["seed"])
        decode = {"do_sample": True, "max_new_tokens": 1, "temperature": TEMPERATURE,
                  "top_k": 0, "top_p": 1.0, "logits_processor": LogitsProcessorList([scores])}
        if self.backend == "internvl":
            tile = rgb.resize((448, 448), Image.Resampling.BICUBIC)
            tensor = torch.from_numpy(np.array(tile)).permute(2, 0, 1).float() / 255
            pixels = ((tensor - self.mean) / self.std).unsqueeze(0).to("cuda:0", dtype=torch.bfloat16)
            prompt = "<image>\n" + prompt
            response = self.model.chat(self.tokenizer, pixels, prompt, decode, num_patches_list=[1])
        else:
            response = self.model.generate_text([rgb], prompt, seed=request["seed"], **decode).text
        if response not in options or scores.probabilities is None:
            raise RuntimeError(f"Unexpected model output {response!r}")
        return {
            "action": options[response], "raw_response": response, "model": self.identity["model"],
            "revision": self.identity["revision"], "seed": request["seed"], "step": request["step"],
            "rgb_sha256": image_hash, "rgb_size": rgb.size,
            "allowed_actions": allowed, "probabilities": dict(zip(allowed, scores.probabilities)),
            "source_sha256": self.identity["source_sha256"], "seconds": time.monotonic() - start,
            "utc": datetime.now(timezone.utc).isoformat(), "prompt": prompt,
        }


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, result):
        data = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status": "ready", **self.server.policy.identity})
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path != "/act":
            self.reply(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Invalid body size")
            request = json.loads(self.rfile.read(length))
            rgb, image_hash = observation(request)
        except (ValueError, TypeError, KeyError, OSError, AttributeError) as exc:
            self.reply(400, {"error": str(exc)})
            return
        try:
            result = self.server.policy.act(request, rgb, image_hash)
            self.server.decision_log.write(json.dumps(result, allow_nan=False) + "\n")
            self.server.decision_log.flush()
        except Exception as exc:
            traceback.print_exc()
            self.reply(500, {"error": str(exc)})
            return
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--backend", choices=("internvl", "qwen-drive"), default="internvl")
    parser.add_argument("--port", type=int, default=18779)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        parser.error("Select exactly one physical GPU with CUDA_VISIBLE_DEVICES")
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        model_dir = args.model_dir or Path(DEFAULT_MODEL if args.backend == "internvl" else QWEN_MODEL)
        server.policy = Policy(model_dir, args.backend)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf8") as server.decision_log:
            print(json.dumps(server.policy.identity), flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()

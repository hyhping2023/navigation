"""Pretrained BLIP-2 image/text cosine relevance for three overlapping view sectors."""
from pathlib import Path
import numpy as np


class SemanticRelevance:
    def __init__(self, config, device):
        import torch
        from transformers import AutoProcessor, Blip2ForImageTextRetrieval
        path=Path(__file__).parent/"weights/blip2_itm"
        self.processor=AutoProcessor.from_pretrained(path,local_files_only=True)
        self.model=Blip2ForImageTextRetrieval.from_pretrained(path,local_files_only=True,
            torch_dtype=torch.float32).to(device).eval()
        self.torch,self.device,self.config=torch,device,config

    def score(self, rgb, category):
        from PIL import Image
        w=rgb.shape[1]
        images=[Image.fromarray(rgb[:,int(w*a):int(w*b)]) for a,b in [(0.,.5),(.25,.75),(.5,1.)]]
        prompt=self.config["categories"].get(category,{}).get("semantic_prompt",f"a {category}")
        inputs=self.processor(images=images,text=[prompt]*3,return_tensors="pt",padding=True).to(self.device)
        with self.torch.inference_mode(),self.torch.autocast("cuda",dtype=self.torch.bfloat16):
            output=self.model(**inputs,use_image_text_matching_head=False)
        values=output.logits_per_image.float().detach().cpu().numpy()
        values=np.diag(values) if values.ndim==2 else values.reshape(-1)
        if len(values)!=3 or not np.isfinite(values).all():raise ValueError("Invalid semantic relevance output")
        return values.astype(np.float32)

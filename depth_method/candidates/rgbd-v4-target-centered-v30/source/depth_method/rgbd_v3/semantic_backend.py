"""Reuse one batch of three BLIP2 image sectors for all task categories."""
import numpy as np


def score_categories(backend,rgb,categories):
    from PIL import Image
    width=rgb.shape[1]
    images=[Image.fromarray(rgb[:,int(width*a):int(width*b)]) for a,b in ((0.,.5),(.25,.75),(.5,1.))]
    prompts=[backend.config['categories'].get(c,{}).get('semantic_prompt',f'a {c}') for c in categories]
    inputs=backend.processor(images=images,text=prompts,return_tensors='pt',padding=True).to(backend.device)
    with backend.torch.inference_mode(),backend.torch.autocast('cuda',dtype=backend.torch.bfloat16):
        output=backend.model(**inputs,use_image_text_matching_head=False)
    matrix=output.logits_per_image.float().detach().cpu().numpy()
    if matrix.shape!=(3,len(categories)) or not np.isfinite(matrix).all():
        raise ValueError('Image-sector by target-category relevance matrix expected')
    return {category:matrix[:,index].tolist() for index,category in enumerate(categories)}

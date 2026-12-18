"""A single SAM image embedding supplies all survey prompts."""
from pathlib import Path
import json

import numpy as np


class SharedFrameProcessor:
    """The serial worker can consume the active detector's encoding once, on the same request."""
    def __init__(self, processor):
        self.processor = processor
        self.state = None

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def set_image(self, image):
        self.state = self.processor.set_image(image)
        return self.state



def vocabulary():
    return json.loads(Path(__file__).with_name('survey.json').read_text())


def survey(model, rgb, active_category, active_masks, prompts, state):
    """Preserve every instance of every configured class; also query generic objects."""
    items = [dict(label=active_category, mask=item['mask'], score=item['score']) for item in active_masks]
    with model.torch.inference_mode(), model.torch.autocast('cuda', dtype=model.torch.bfloat16):
        model.processor.reset_all_prompts(state)
        for label, prompt in prompts.items():
            if label == active_category:
                continue
            result = model.processor.set_text_prompt(state=state, prompt=prompt)
            for item in model._decode(result, rgb.shape[:2]):
                mask = item['mask']
                if label == 'object' and any(
                    np.count_nonzero(mask & other['mask']) >
                    .65 * np.count_nonzero(mask | other['mask']) for other in items
                ):
                    continue
                items.append(dict(label=label, mask=mask, score=item['score']))
    return items

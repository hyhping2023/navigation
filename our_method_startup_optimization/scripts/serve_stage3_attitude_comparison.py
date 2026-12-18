"""Uniform GPU warmup followed by the original/servo/MPC attitude ablation."""
import json
import pickle
import time
import hashlib
import numpy as np
from PIL import Image
from scripts import serve_stage3_fast_comparison as fast
from rgbnav.stage3_attitude import AttitudeStage3Navigator


class WarmService(fast.FastService):
    def __init__(self,config,folder,device):
        super().__init__(config,folder,device)
        state=pickle.loads(self.checkpoint_state)['policy'];category=state['category']
        source=folder/'common_entry_rgb.png';image=np.asarray(Image.open(source).convert('RGB'))
        began=time.perf_counter()
        for _ in range(2):
            self.policy.perception.detect(image,category)
            self.policy.semantics.score(image,category)
        import torch
        torch.cuda.synchronize()
        (folder/'model_warmup.json').write_text(json.dumps(dict(passed=True,iterations=2,
            wall_s=time.perf_counter()-began,source_rgb_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source='same past stage3 entry image, outputs discarded',warmup_results_enter_target_state=False,
            all_variants_start_after_warmup=True),indent=2)+'\n')


if __name__=='__main__':
    fast.base.Stage3Navigator=AttitudeStage3Navigator
    fast.base.Service=WarmService
    fast.base.main()

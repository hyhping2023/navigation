"""Real current-frame class masks and short support-instance prompts."""
from rgbdnav.targets import SAM31Camera
from PIL import Image
import numpy as np


def compose_sink_parts(faucets,basins):
    """Pair real masks; the receiver must also verify their same-frame depth.

    A container alone is never a sink. Ambiguous pairings are discarded, and
    no synthesized pixels or support-table masks enter the target mask.
    """
    def bounds(item):
        mask=np.asarray(item['mask'],bool);y,x=np.nonzero(mask)
        if len(x)<20 or float(item['score'])<.45:return None
        return np.array([x.min(),y.min(),x.max()+1,y.max()+1],float)
    candidates=[]
    for i,basin in enumerate(basins):
        b=bounds(basin)
        if b is None or np.asarray(basin['mask']).sum()<128:continue
        width,height=b[2:]-b[:2]
        for j,faucet in enumerate(faucets):
            f=bounds(faucet)
            if f is None or np.shape(faucet['mask'])!=np.shape(basin['mask']):continue
            fw,fh=f[2:]-f[:2];fx=(f[0]+f[2])/2
            if (b[0]-.1*width<=fx<=b[2]+.1*width and .2*height<=fh<=2.5*height
                    and fw<=.6*width and b[1]-.5*height<=f[3]<=b[1]+.4*height
                    and (f[1]+f[3])/2<b[1]):
                candidates.append((i,j,b,f))
    result=[]
    for i,j,b,f in candidates:
        if sum(x[0]==i for x in candidates)!=1 or sum(x[1]==j for x in candidates)!=1:continue
        basin,faucet=basins[i],faucets[j]
        result.append(dict(mask=basin['mask'],score=min(float(basin['score']),float(faucet['score'])),
            identity_part_mask=faucet['mask'],identity_evidence=dict(method='sink_faucet_basin_pair_v1',
                prompts=['faucet','black container'],part_scores=[float(faucet['score']),float(basin['score'])],
                faucet_bbox=f.tolist(),basin_bbox=b.tolist(),depth_verification_required=True)))
    return result


class StationSAM(SAM31Camera):
    def detect(self,frame,category):
        return self._scene(frame,category,False)[0]

    def detect_scene(self,frame,category):
        return self._scene(frame,category,True)

    def _scene(self,frame,category,include_context):
        model=self.model
        prompts={'fridge':['refrigerator','mini fridge'],'board':['cutting board'],
            'sink':['sink','washbasin','kitchen sink']}[category]
        experiment=getattr(self,'config',{}).get('development',{}).get('stage2_navigation',{}).get('semantic_experiment',{})
        centered=getattr(self,'config',{}).get('development',{}).get('stage2_navigation',{}).get('target_centered_mode',False)
        self.last_context_surfaces=[]
        self.last_identity_landmarks=[]
        if experiment.get('enabled',False):
            override=experiment.get('target_prompts',{}).get(category)
            if override is not None:
                if not isinstance(override,list) or not 1<=len(override)<=3 or any(not isinstance(p,str) or not 1<=len(p)<=64 for p in override):
                    raise ValueError('Bounded explicit target prompts required')
                prompts=override
        with model.torch.inference_mode(),model.torch.autocast('cuda',dtype=model.torch.bfloat16):
            state=model.processor.set_image(Image.fromarray(frame.rgb));targets=[]
            for prompt in prompts:
                found=model._decode(model.processor.set_text_prompt(state=state,prompt=prompt),frame.rgb.shape[:2])
                for candidate in found:
                    if not any((candidate['mask']&x['mask']).sum()/max(1,(candidate['mask']|x['mask']).sum())>.65 for x in targets):targets.append(candidate)
            parts=experiment.get('sink_parts',{})
            continuous_parts=parts.get('observe_with_primary',False)
            if continuous_parts and (parts.get('prefer_depth_verifiable_pair') is not True or
                    parts.get('retain_known_faucet') is not True):
                raise ValueError('Continuous sink parts require separate known-component transport and depth-verifiable pairs')
            if category=='sink' and (not targets or continuous_parts) and experiment.get('enabled',False) and parts.get('enabled',False):
                if parts.get('revision')!='sink-faucet-basin-pair-v1':raise ValueError('Unknown sink parts contract')
                faucets=model._decode(model.processor.set_text_prompt(state=state,prompt='faucet'),frame.rgb.shape[:2])
                basins=model._decode(model.processor.set_text_prompt(state=state,prompt='black container'),frame.rgb.shape[:2])
                paired=compose_sink_parts(faucets,basins)
                # A primary 2-D mask may be only a small local patch. Obtain
                # the actual basin/component observations on the same image;
                # the receiver still must validate their current 3-D relation.
                if not targets or continuous_parts and paired:targets=paired
                if parts.get('retain_known_faucet',False):
                    # Separate observations, never faucet-as-sink detections.
                    self.last_identity_landmarks=[dict(d,label='faucet') for d in faucets]
            surfaces=list(targets) if category!='board' and not centered else []
            if not centered and (targets or include_context):
                for prompt in (['table'] if category=='board' else ['sink'] if category=='sink' else ['refrigerator door']):
                    surfaces+=model._decode(model.processor.set_text_prompt(state=state,prompt=prompt),frame.rgb.shape[:2])
            if not centered and include_context and experiment.get('enabled',False):
                context=experiment.get('search_context_prompts',{}).get(category,[])
                if (not isinstance(context,list) or len(context)>2 or
                        any(not isinstance(p,str) or not 1<=len(p)<=64 for p in context)):
                    raise ValueError('Bounded search-only context prompts required')
                for prompt in context:
                    self.last_context_surfaces+=model._decode(
                        model.processor.set_text_prompt(state=state,prompt=prompt),frame.rgb.shape[:2])
        return [dict(d,surfaces=surfaces) for d in targets],surfaces

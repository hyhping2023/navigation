"""Local Qwen chat transport. No simulator, target map or actuator imports."""
import base64
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request

from PIL import Image, ImageDraw

MODEL = 'qwen3.8-27b-fp8'
GENERATION = {'max_tokens':640, 'temperature':0, 'top_p':1, 'top_k':-1,
              'seed':20261115, 'chat_template_kwargs':{'enable_thinking':False}}


def prepare_image(image_paths):
    paths=[Path(p) for p in image_paths]
    if not 1 <= len(paths) <= 2:
        raise ValueError('One current image or entry/current pair required')
    images=[Image.open(p).convert('RGB') for p in paths]
    binding=[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
              'size':list(im.size)} for p,im in zip(paths,images)]
    if len(paths)==1:
        data=paths[0].read_bytes()
        return data, {'mode':'original_single_image','sources':binding,'panels':[]}
    width=max(im.width for im in images)
    height=sum(im.height+28 for im in images)
    montage=Image.new('RGB',(width,height),'#20232a');draw=ImageDraw.Draw(montage)
    panels=[];top=0
    for i,im in enumerate(images):
        draw.text((8,top+7),f'Image-{i+1}: '+('ENTRY / EARLIER' if i==0 else 'CURRENT / LATEST'),fill='white')
        montage.paste(im,(0,top+28))
        panels.append({'image_number':i+1,'xyxy_pixels':[0,top+28,im.width,top+28+im.height]})
        top+=28+im.height
    buffer=io.BytesIO();montage.save(buffer,format='PNG')
    return buffer.getvalue(), {'mode':'lossless_vertical_pair_with_explicit_headers','sources':binding,
                              'montage_size':list(montage.size),'panels':panels}


def call(image_paths,prompt,*,api_base='http://127.0.0.1:18527/v1'):
    image,layout=prepare_image(image_paths)
    if prompt.count('<image>') != len(image_paths):
        raise ValueError('Prompt/image marker mismatch')
    if len(image_paths)==1:
        parts=prompt.split('<image>')
        content=[{'type':'text','text':parts[0]},
                 {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image).decode()}},
                 {'type':'text','text':parts[1]}]
    else:
        instruction=('The attached image is a lossless vertical contact sheet of two observations. '
                     'Image-1 is the top ENTRY panel; Image-2 is the bottom CURRENT panel. '
                     'They are two times, not two physical rooms. Use the bottom panel for current state.\n')
        content=[{'type':'text','text':instruction},
                 {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image).decode()}},
                 {'type':'text','text':prompt.replace('<image>','[panel in attached contact sheet]')}]
    payload={'model':MODEL,'messages':[{'role':'user','content':content}],**GENERATION}
    body=json.dumps(payload).encode();started=time.monotonic()
    request=urllib.request.Request(api_base+'/chat/completions',data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=120) as response:
        result=json.load(response)
    choice=result['choices'][0]
    return {'raw_response':choice['message'].get('content') or '', 'finish_reason':choice['finish_reason'],
            'completion_tokens':result['usage']['completion_tokens'],'api_response':result,
            'api_payload_sha256':hashlib.sha256(body).hexdigest(),'image_sha256':hashlib.sha256(image).hexdigest(),
            'image_layout':layout,'generation':GENERATION,'seconds':time.monotonic()-started}

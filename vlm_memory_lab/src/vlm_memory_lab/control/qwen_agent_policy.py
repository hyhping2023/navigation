"""Explicit model-owned short-step decisions, retaining unknown and reverse."""
import json
import math

from .proposal_prompt import action_menu


GROUND_PROMPT=('Image-1: <image>\nInspect the current RGB image without any candidate rectangles. '
    'Is a cutting board visibly present? Do not infer it from a table or room type. '
    'Return only JSON {"visible":true or false or null,"bbox_xyxy":[x1,y1,x2,y2] or null,"evidence":"one short visual observation"}. '
    'Use normalized 0..1000 integer coordinates of the original image. Box the visible flat board body, excluding its handle. '
    'If absent use false; if uncertain use null. In either case bbox_xyxy must be null. No movement instructions.')


def validate_ground(value):
    if not isinstance(value,dict) or set(value)!={'visible','bbox_xyxy','evidence'} or not isinstance(value['evidence'],str):
        raise ValueError('invalid_grounding_schema')
    visible=value['visible'];box=value['bbox_xyxy']
    if visible is not None and type(visible) is not bool:raise ValueError('invalid_visibility')
    if visible is True:
        if not isinstance(box,list) or len(box)!=4 or not all(type(x) is int and 0<=x<=1000 for x in box) or not box[0]<box[2] or not box[1]<box[3]:
            raise ValueError('invalid_grounding_box')
    elif box is not None:raise ValueError('invalid_absent_box')
    return visible is True


def agent_prompt(context,entry_frame_id,current_frame_id):
    allowed=[{'skill':x['skill'],'args':x['args']} for x in action_menu(context) if x['eligible_for_proposal']]
    allowed += [{'skill':'observe','args':{}},{'skill':'stop','args':{}}]
    return ('You control one short segment of a classroom robot approaching a cutting-board worktable. '
        'Choose the next action from current state; an incomplete earlier movement is not a debt. '
        'Allowed skills/args are evidence constraints, not a recommended action order: '+json.dumps(allowed)+'. '
        'Choose useful progress when target geometry and pose support it. Observation is useful for missing or conflicting evidence, '
        'not as a repeated default when the stopped current view already provides the needed measurement. '
        'If the measured clearance is above the desired band, consider a supported approach; if too close, consider supported reverse; '
        'if facing error is material, consider a supported turn. Never choose a direction absent from the allowed list. '
        'Only the runtime can admit and execute your choice. It will stop after at most 0.2 seconds and provide a NEW observation. '
        'The signed distance/angle is a request bound, not actual executed progress. Never automatically fill unused distance. '
        'Do not claim arrival in this bounded integration test. Arrival requires identity, position and orientation together. '
        'Keep reverse available as a normal action; do not invent an automatic exit plan. '
        'Return only JSON {"observation_id":integer,"skill":"translate|rotate|observe|stop","args":object,"arrival_claim":false,"reason":"one sentence grounded in current evidence"}. '
        'Copy the current observation_id.\n'
        f'Image-1: <image> (entry frame {entry_frame_id})\nImage-2: <image> (current frame {current_frame_id})\n'
        'Measured context:\n'+json.dumps(context))


def validate_proposal(value,context):
    if not isinstance(value,dict) or set(value)!={'observation_id','skill','args','arrival_claim','reason'}:
        raise ValueError('invalid_agent_proposal_schema')
    if type(value['observation_id']) is not int or value['observation_id']!=context['observation_id'] or value['arrival_claim'] is not False or not isinstance(value['reason'],str):
        raise ValueError('invalid_agent_proposal_identity')
    allowed=[{'skill':x['skill'],'args':x['args']} for x in action_menu(context) if x['eligible_for_proposal']]
    allowed += [{'skill':'observe','args':{}},{'skill':'stop','args':{}}]
    args=value['args']
    if not isinstance(args,dict) or any(type(v) is bool or isinstance(v,(int,float)) and not math.isfinite(v) for v in args.values()):
        raise ValueError('invalid_agent_proposal_arguments')
    if {'skill':value['skill'],'args':args} not in allowed:raise ValueError('proposal_not_in_measured_allowed_set')
    return True

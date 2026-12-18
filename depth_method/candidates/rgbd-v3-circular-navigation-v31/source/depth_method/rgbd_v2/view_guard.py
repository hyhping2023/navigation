"""Rank rates only after each current view, swept volume and lease passes."""
import numpy as np


def supported_heading_rate(pose,desired_w,horizon,view_support,body_check,lease_check,
                           rates=(.25,.12,.06),minimum_support=.6):
    if (not np.isfinite([desired_w,horizon,minimum_support]).all() or
            horizon<=0 or not 0<minimum_support<=1 or abs(desired_w)>.4):
        raise ValueError('Invalid current-heading request')
    if desired_w==0:return None,[]
    candidates=sorted({min(abs(desired_w),float(x)) for x in rates if 0<x<=.25},reverse=True)
    records=[]
    for rate in candidates:
        command=np.array([0.,np.copysign(rate,desired_w)])
        support=float(view_support(pose,command,horizon))
        record=dict(command_vw=command.tolist(),support=support,body=False,all_brakes=False)
        records.append(record)
        if not np.isfinite(support) or support<minimum_support:continue
        record['body']=bool(body_check(pose,command,horizon))
        if not record['body']:continue
        record['all_brakes']=bool(lease_check(pose,command))
        if record['all_brakes']:return command,records
    return None,records


"""One recovery action lifecycle, charged by actual receiver application."""
import numpy as np
from .recovery import Recovery


class ActionBudget(Recovery):
    def reset(self):
        super().reset()
        self.active=None;self.receipt=None;self.events=[];self.serial=0

    def select(self,kind,frame,**parameters):
        if self.active is not None or self.attempts>=self.p['maximum_recoveries']:return False
        self.serial+=1
        self.active=dict(parameters,id=self.serial,kind=kind,selected_s=frame.time_s,
            issued_s=None,applied_s=None,counted=False)
        self.pending=None
        return True

    def issue(self,frame,command):
        action=self.active
        if action is None or not np.any(command):return
        if action['issued_s'] is None:action['issued_s']=frame.time_s
        self.receipt=dict(action=action,sequence=frame.sequence,time_s=frame.time_s,
            command=np.asarray(command,float).copy())

    def observe_applied(self,frame,applied):
        receipt=self.receipt
        if receipt is None:return
        self.receipt=None
        action=receipt['action'];applied=np.asarray(applied,float);requested=receipt['command']
        if action['counted'] or frame.sequence<=receipt['sequence'] or frame.time_s<=receipt['time_s']:return
        axis=0 if requested[0]!=0 else 1
        if applied[axis]*requested[axis]<=0 or abs(applied[axis])<=.005:return
        action['counted']=True;action['applied_s']=frame.time_s;self.attempts+=1
        self.last=dict(action=action['kind'],action_id=action['id'],attempt=self.attempts,
            selected_s=action['selected_s'],issued_s=action['issued_s'],applied_s=frame.time_s,
            budget_basis='receiver_applied_nonzero_command_after_certified_request')
        self.events.append(dict(self.last,event='applied'))
        self.events=self.events[-32:]

    def finish(self,reason,stamp):
        action=self.active
        if action is not None:
            self.events.append(dict(event='finished',action=action['kind'],action_id=action['id'],
                reason=reason,time_s=stamp,counted=action['counted'],attempt=self.attempts))
            self.events=self.events[-32:]
        self.active=None

    def diagnostics(self):
        result=super().diagnostics()
        a=self.active
        result.update(attempts=self.attempts,maximum_attempts=self.p['maximum_recoveries'],
            active=None if a is None else {k:a[k] for k in ('id','kind','selected_s','issued_s','applied_s','counted')},
            events=self.events.copy(),budget_basis='receiver_applied_nonzero_command')
        return result

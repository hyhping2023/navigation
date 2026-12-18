"""Diagnostic only: timestamp existing cyclic-GC pauses without changing GC."""
import gc,os,time
_target=os.environ.get('NAV_GC_TRACE_DIRECTORY')
if _target:
    _fd=os.open(os.path.join(_target,str(os.getpid())+'.gc.log'),os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    def _trace(phase,info):
        if info['generation']>=1:
            os.write(_fd,(str(time.perf_counter())+' '+phase+' '+str(info['generation'])+'\n').encode())
    gc.callbacks.append(_trace)

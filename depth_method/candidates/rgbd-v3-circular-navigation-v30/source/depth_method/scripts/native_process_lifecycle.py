"""Inspect/stop only processes bound to one newly created native output folder."""
import argparse,json,os,signal,time
from pathlib import Path


def process_identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(start_ticks=int(fields[19]),state=fields[0],pgrp=int(fields[2]))
    except (FileNotFoundError,ProcessLookupError):return None


def receipt(pid):
    identity=process_identity(pid)
    return dict(pid=pid,**(identity or {}))


def owned_processes(folder):
    folder=Path(folder).resolve();found=[];errors=[]
    for filename in ('launcher_process.json','launch.json'):
        path=folder/filename
        if not path.exists():continue
        try:
            data=json.loads(path.read_text());pid=int(data['pid']);identity=process_identity(pid)
            if identity is None or identity['state']=='Z':continue
            if identity['start_ticks']!=data.get('start_ticks'):
                # PID reuse is a different process, never ours to terminate.
                continue
            env=Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
            marker=('FEMTO_STARTUP_OUTPUT='+str(folder)).encode()
            if marker not in env:
                errors.append(dict(receipt=filename,pid=pid,reason='ownership_marker_mismatch'));continue
            found.append(dict(receipt=filename,pid=pid,**identity))
        except (OSError,ValueError,KeyError) as error:
            errors.append(dict(receipt=filename,error=repr(error)))
    return found,errors


def inspect_or_stop(folder,stop=False):
    folder=Path(folder).resolve()
    if stop and folder.exists():
        (folder/'CANCEL_LAUNCH').touch()
    processes,errors=owned_processes(folder)
    if stop:
        for proc in processes:
            try:
                if proc['receipt']=='launch.json' and proc['pgrp']==proc['pid']:
                    os.killpg(proc['pid'],signal.SIGTERM)
                else:os.kill(proc['pid'],signal.SIGTERM)
            except ProcessLookupError:pass
        until=time.monotonic()+20.
        while time.monotonic()<until:
            remaining,errors=owned_processes(folder)
            if not remaining:break
            time.sleep(.1)
        remaining,errors=owned_processes(folder)
        for proc in remaining:
            try:
                if proc['receipt']=='launch.json' and proc['pgrp']==proc['pid']:
                    os.killpg(proc['pid'],signal.SIGKILL)
                else:os.kill(proc['pid'],signal.SIGKILL)
            except ProcessLookupError:pass
        if remaining:time.sleep(.2)
    active,errors=owned_processes(folder)
    return dict(folder=str(folder),stop_requested=stop,initial=processes,active=active,
        ownership_errors=errors,confirmed_quiescent=not active and not errors)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--stop',action='store_true')
    a=p.parse_args();print(json.dumps(inspect_or_stop(a.folder,a.stop)),flush=True)

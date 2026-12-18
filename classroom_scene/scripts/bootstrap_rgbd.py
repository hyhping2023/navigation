"""Submit the guarded Kit job through loopback even before viewport-ready."""
import argparse,json,socket,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True);p.add_argument('--folder',type=Path,required=True);a=p.parse_args()
script=Path(__file__).resolve().parent/'record_rgbd_cases.py'
code='from pathlib import Path\nexec(compile(Path('+repr(str(script))+').read_text(),'+repr(str(script))+',"exec"))\n'
started=time.monotonic()
while time.monotonic()-started<180:
    if (a.folder/'progress.json').exists():print('Entry already running',flush=True);break
    log=(a.folder/'isaac.log').read_text(errors='replace')
    if 'isaacsim.exp.full-' in log:
        try:
            with socket.create_connection(('127.0.0.1',a.port),timeout=2) as s:
                s.settimeout(20);s.sendall(code.encode());s.shutdown(socket.SHUT_WR);reply=b''
                while True:
                    b=s.recv(65536)
                    if not b:break
                    reply+=b
            (a.folder/'bootstrap_receipt.json').write_text(reply.decode());print(reply.decode(),flush=True);break
        except (OSError,TimeoutError) as e:print(str(e),flush=True)
    time.sleep(2)
else:raise RuntimeError('Kit loopback bootstrap timeout')

"""HTTPS reverse proxy from the headset LAN to the SSH-forwarded collector."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import argparse
import ssl


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='0.0.0.0')
    parser.add_argument('--port',type=int,default=8768)
    parser.add_argument('--upstream',default='http://127.0.0.1:8767')
    parser.add_argument('--cert',required=True)
    parser.add_argument('--key',required=True)
    args=parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*_): pass
        def do_GET(self): self.forward()
        def do_POST(self): self.forward()
        def forward(self):
            length=int(self.headers.get('Content-Length','0'))
            if length>8*1024*1024:
                self.send_error(413);return
            body=self.rfile.read(length) if length else None
            request=Request(args.upstream+self.path,data=body,method=self.command,
                            headers={'Content-Type':self.headers.get('Content-Type','application/json'),
                                     'Host':self.headers.get('Host','')})
            try:
                response=urlopen(request,timeout=30)
                code=response.status; payload=response.read(); content=response.headers.get('Content-Type','application/octet-stream')
            except HTTPError as error:
                code=error.code;payload=error.read();content=error.headers.get('Content-Type','application/json')
            except Exception as error:
                code=502;payload=(str(error)+'\n').encode();content='text/plain; charset=utf-8'
            self.send_response(code)
            self.send_header('Content-Type',content)
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Connection','close')
            self.end_headers()
            self.wfile.write(payload)
            self.close_connection=True

    server=ThreadingHTTPServer((args.host,args.port),Handler)
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);context.load_cert_chain(args.cert,args.key)
    server.socket=context.wrap_socket(server.socket,server_side=True)
    print(f'Pico 页面 https://{args.host}:{args.port}/pico',flush=True)
    server.serve_forever()

if __name__=='__main__':main()

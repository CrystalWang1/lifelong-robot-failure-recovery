"""Local observation-only dashboard. Proxy fixed read-only paths only."""
import argparse
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen
from urllib.error import HTTPError
from urllib.parse import urlsplit
from http.client import HTTPException

def make_handler(robot_base, failure_url, html):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            headers = {}
            if path == '/':
                code, kind, body = 200, 'text/html; charset=utf-8', html
            elif path in ('/telemetry', '/camera.jpg', '/failures'):
                endpoint = failure_url if path == '/failures' else robot_base + path
                try:
                    with urlopen(endpoint, timeout=2) as r:
                        code, kind, body = r.status, r.headers.get('Content-Type'), r.read(4000001)
                        if len(body) > 4000000:
                            raise ValueError("Response exceeds size limit")
                        headers = {k:r.headers[k] for k in ('X-Frame-Sequence','X-Frame-Age-Sec') if k in r.headers}
                except HTTPError as e:
                    code, kind, body = e.code, 'text/plain', b'Endpoint unavailable'
                except (OSError, ValueError, HTTPException):
                    code, kind, body = 503, 'text/plain', b'Failure service unavailable' if path == '/failures' else b'Robot connection unavailable'
            else:
                code, kind, body = 404, 'text/plain', b'Not found'
            self.send_response(code)
            self.send_header('Content-Type', kind or 'application/octet-stream')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control','no-store')
            for k,v in headers.items():
                self.send_header(k,v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self,*args):
            pass
    return Handler

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robot', default='192.168.68.103')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--failure-port', type=int, default=8766)
    args = p.parse_args()
    base = f'http://{args.robot}:8082'
    failure_url = f'http://127.0.0.1:{args.failure_port}/failures'
    html = Path(__file__).with_name('index.html').read_bytes()
    print(f'ML-CARP dashboard: http://127.0.0.1:{args.port}', flush=True)
    print(f'Read-only robot endpoint: {base}', flush=True)
    print(f'Local failure service: {failure_url}', flush=True)
    with ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(base,failure_url,html)) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == '__main__':
    main()

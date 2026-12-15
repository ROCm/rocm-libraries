"""Temporary capability-protected, read-only transfer of this task's export bundles."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
import json,secrets
W=Path(__file__).resolve().parents[1];token=secrets.token_urlsafe(32)
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  prefix='/'+token+'/'
  if not self.path.startswith(prefix):self.send_error(404);return
  name=self.path[len(prefix):]
  if not name.startswith('transfer-') or '/' in name or not name.endswith('.tar.gz'):self.send_error(404);return
  p=W/'results'/name
  if not p.is_file():self.send_error(404);return
  self.send_response(200);self.send_header('Content-Length',str(p.stat().st_size));self.end_headers()
  with p.open('rb') as f:
   while data:=f.read(1024*1024):self.wfile.write(data)
 def log_message(self,*args):pass
s=HTTPServer(('0.0.0.0',0),Handler)
(W/'results/transfer-http.json').write_text(json.dumps(dict(port=s.server_port,token=token)))
s.serve_forever()

"""Mock vLLM for tests/stand: the real one's auth surface (key on /v1, /v2, /inference only;
/invocations, /tokenize, /metrics, /health open — or no key at all, as behind `gwctl proxy`),
SSE streaming, and a tool-call answer for `gwctl verify`."""
import http.server
import json
import os
import socketserver
import sys
import time

KEY = ("Bearer " + os.environ["VLLM_API_KEY"]) if os.environ.get("VLLM_API_KEY") else None
HOST, PORT = sys.argv[1], int(sys.argv[2])


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        got = self.headers.get("Authorization")
        auth = "none" if not got else ("engine-key" if got == KEY else "other")
        sys.stdout.write(f"mock {self.command} {self.path} auth={auth}\n")
        sys.stdout.flush()

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _authed(self):
        if KEY and self.path.startswith(("/v1", "/v2", "/inference")) and \
                self.headers.get("Authorization") != KEY:
            self._json(401, {"error": "Unauthorized"})
            return False
        return True

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {})
        if self.path == "/metrics":
            return self._json(200, {"metrics": 1})
        if not self._authed():
            return
        if self.path == "/v1/models":
            return self._json(200, {"data": [{"id": "m"}]})
        self._json(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/invocations":
            return self._json(200, {"open": "no key needed — like real vLLM"})
        if self.path == "/tokenize":
            return self._json(200, {"count": 3})
        if not self._authed():
            return
        if self.path != "/v1/chat/completions":
            return self._json(404, {})
        if body.get("stream"):
            n = int(body.get("chunks", 5))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(n):
                d = f'data: {{"i":{i},"t":{time.time():.2f}}}\n\n'.encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(d), d))
                self.wfile.flush()
                time.sleep(float(body.get("gap", 0.5)))
            self.wfile.write(b"0\r\n\r\n")
            return
        if body.get("tools"):
            args = json.dumps({"client": "ACME", "amounts": [17250, 9800, 23450]})
            return self._json(200, {"choices": [{"finish_reason": "tool_calls", "message": {
                "tool_calls": [{"function": {"name": "sum_invoices", "arguments": args}}]}}]})
        self._json(200, {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]})


class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


S((HOST, PORT), H).serve_forever()

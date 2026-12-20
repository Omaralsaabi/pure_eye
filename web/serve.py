"""Static server for the web benchmark with cross-origin isolation (COOP/COEP), which
multi-threaded WASM needs. Browser extensions can enable the same isolation through
`cross_origin_embedder_policy` / `cross_origin_opener_policy` in manifest.json."""

import http.server
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

SAVE = Path("runs/speed")  # web/speed.html posts its timings here


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        wait = re.fullmatch(r"/wait/([0-9]{1,2})", self.path)
        if wait:  # cooling pause for web/speed.html: browsers stretch timers in hidden pages, not requests
            time.sleep(int(wait[1]))
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        """Save timings from our own page: same origin only, plain names, JSON only, size-limited."""
        name = re.fullmatch(r"/save/([a-z0-9_-]{1,60})", self.path)
        size = int(self.headers.get("Content-Length") or 0)
        host = self.headers.get("Host", "")
        if not name or size > 2_000_000 or self.headers.get("Origin") != f"http://{host}" or not re.fullmatch(r"(localhost|127\.0\.0\.1):\d+", host):
            self.send_error(403)
            return
        data = json.loads(self.rfile.read(size))
        SAVE.mkdir(parents=True, exist_ok=True)
        (SAVE / f"{name[1]}.json").write_text(json.dumps(data, indent=1))
        self.send_response(204)
        self.end_headers()


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 256  # the default of 5 resets connections when a page loads many images


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    directory = sys.argv[2] if len(sys.argv) > 2 else "web"
    Server(("127.0.0.1", port), partial(Handler, directory=directory)).serve_forever()

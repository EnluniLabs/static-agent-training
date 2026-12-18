"""Serve only the Buddy dashboard and its read-only statistics."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
ROUTES = {'/': ('index.html', 'text/html; charset=utf-8'),
          '/history.json': ('history.json', 'application/json'),
          '/status.json': ('status.json', 'application/json'),
          '/benchmark-128.json': ('benchmark-128.json', 'application/json'),
          '/heldout-traces.json.gz': ('heldout-traces.json.gz', 'application/gzip')}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = urlsplit(self.path).path
        item = ROUTES.get(route)
        if re.fullmatch(r'/navigation-[0-9]{5}\.json', route):
            item = (route[1:], 'application/json')
        if item is None:
            self.send_error(404)
            return
        try:
            path = Path((ROOT/'runs/SPLUS_BUDDY_CURRENT_RUN.txt').read_text().strip())
            directory = (ROOT/path).resolve()
            directory.relative_to(ROOT/'runs')
            file = (directory/item[0]).resolve()
            file.relative_to(directory)
            data = file.read_bytes()
        except (OSError, ValueError):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', item[1])
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 8770), Handler).serve_forever()

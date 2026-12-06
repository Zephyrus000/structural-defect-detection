"""Serve the UAV console on the host and forward its API calls to inference."""

import argparse
import http.client
import shutil
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

LOOPBACK = "127.0.0.1"
WEB_DIRECTORY = Path(__file__).resolve().parents[1] / "web" / "uav"
MAX_REQUEST_BYTES = 26 * 1024**2  # The 25 MiB upload limit plus multipart framing.


class WebHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, api_port, **kwargs):
        self.api_port = api_port
        super().__init__(*args, directory=str(WEB_DIRECTORY), **kwargs)

    def do_GET(self):
        self.serve_request()

    def do_HEAD(self):
        self.serve_request()

    def do_POST(self):
        self.serve_request()

    def do_PATCH(self):
        self.serve_request()

    def serve_request(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/v1/"):
            self.forward_api()
            return
        if self.command not in {"GET", "HEAD"}:
            self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
            return
        if path in {"/", "/uav"}:
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/uav/")
            self.end_headers()
            return
        if not path.startswith("/uav/"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        self.path = self.path.removeprefix("/uav")
        if self.command == "HEAD":
            super().do_HEAD()
        else:
            super().do_GET()

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND)

    def forward_api(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0 or self.headers.get("Transfer-Encoding"):
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        if length > MAX_REQUEST_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        body = self.rfile.read(length) if length else None
        headers = {name: self.headers[name] for name in ("Content-Type", "Accept")
                   if name in self.headers}
        upstream = http.client.HTTPConnection(LOOPBACK, self.api_port, timeout=300)
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
        except TimeoutError:
            upstream.close()
            self.send_error(HTTPStatus.GATEWAY_TIMEOUT, "Inference API timed out")
            return
        except (OSError, http.client.HTTPException):
            upstream.close()
            self.send_error(HTTPStatus.BAD_GATEWAY, "Inference API is unavailable")
            return

        try:
            self.send_response(response.status)
            for name in ("Content-Type", "Content-Length", "Cache-Control", "Location", "Allow"):
                value = response.getheader(name)
                if value is not None:
                    self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(response, self.wfile)
        finally:
            upstream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Host web port")
    parser.add_argument("--api-port", type=int, default=8001, help="Published inference API port")
    args = parser.parse_args()

    def handler(*request):
        return WebHandler(*request, api_port=args.api_port)

    with ThreadingHTTPServer((LOOPBACK, args.port), handler) as server:
        print(f"UAV console: http://{LOOPBACK}:{args.port}/uav/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

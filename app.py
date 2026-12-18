"""Loopback-only server for a local points-mall knowledge base."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from catalog import EXAMPLES, Library

ROOT = Path(__file__).resolve().parent
FILES = {"/": ("index.html", "text/html"), "/ui.css": ("ui.css", "text/css"),
         "/ui.js": ("ui.js", "text/javascript")}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(12)

    def send(self, body, content_type="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        port = self.server.server_port
        hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
        host = self.headers.get("Host", "")
        if host not in hosts or self.headers.get("Origin", "http://" + host) != "http://" + host:
            self.send({"error": "仅允许本机同源请求。"}, status=403)
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        library = self.server.library
        if path in FILES:
            name, kind = FILES[path]
            self.send((ROOT / name).read_bytes(), kind)
        elif path == "/api/health":
            self.send({"ok": True, "status": "ok", "chunks": len(library.index.items)})
        elif path == "/api/catalog":
            self.send({"passages": library.catalog(), "examples": EXAMPLES})
        else:
            self.send({"error": "没有这个页面。"}, status=404)

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get_content_type() != "application/json":
            return self.send({"error": "请使用 application/json。"}, status=415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 200000:
                return self.send({"error": "请求为空或超过 200 KB。"}, status=413)
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("请提交 JSON 对象。")

            def field(name, default=""):
                value = data.get(name, default)
                if not isinstance(value, str):
                    raise ValueError(name + " 应为字符串。")
                value.encode("utf-8")
                return value

            library = self.server.library
            if self.path == "/api/ask":
                result = library.index.ask(field("question", data.get("query", "")),
                                           data.get("top_k", 3), field("previous"))
            elif self.path == "/api/import":
                result = library.save(field("name"), field("text"))
            else:
                return self.send({"error": "没有这个接口。"}, status=404)
            self.send(result)
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            self.send({"error": "请检查 JSON 和 UTF-8 编码。"}, status=400)
        except ValueError as error:
            self.send({"error": str(error)}, status=400)
        except Exception:
            self.send({"error": "本地服务异常，请检查数据目录是否可写。"}, status=500)

    def log_message(self, fmt, *args):
        pass


def make_server(port=8012, db=ROOT / "data" / "library.sqlite3"):
    library = Library(db)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.library = library
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "library.sqlite3")
    args = parser.parse_args()
    with make_server(args.port, args.db) as httpd:
        print(f"Open http://127.0.0.1:{httpd.server_port}/  (Ctrl+C to stop)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass

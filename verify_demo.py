"""Exercise the running HTTP API with isolated synthetic data. No external services."""
import json
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(actual, expected):
    if actual != expected:
        raise AssertionError(f"Expected {expected!r}, got {actual!r}")


@contextmanager
def server():
    with tempfile.TemporaryDirectory() as storage:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        args = [sys.executable, "-B", "-X", "utf8", "app.py", "--port", str(port)]
        args.extend(["--db", str(Path(storage) / "demo.sqlite3")])
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL) as proc:
            def request(path, payload=None):
                conn = HTTPConnection("127.0.0.1", port, timeout=6)
                try:
                    if payload is None:
                        conn.request("GET", path)
                    else:
                        conn.request("POST", path, json.dumps(payload).encode("utf-8"),
                                     {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    body = response.read().decode("utf-8")
                    if response.status != 200:
                        raise RuntimeError(f"{path} returned {response.status}: {body[:160]}")
                    return body if path == "/" else json.loads(body)
                finally:
                    conn.close()

            try:
                for _ in range(100):
                    if proc.poll() is not None:
                        raise RuntimeError("Local server stopped during startup")
                    try:
                        require(request("/api/health")["ok"], True)
                        break
                    except ConnectionError:
                        time.sleep(0.05)
                else:
                    raise TimeoutError("Server did not start in time")
                require("<html" in request("/").lower(), True)
                yield request
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=8)


def verify(call):
    query = {"question": "退货返还的积分有效期会重新计算吗？", "top_k": 2}
    full = call("/api/ask", query)
    require(full["citations"], ["A1", "P2"])
    require(call("/api/ask", dict(query, top_k=1))["answered"], False)
    follow = call("/api/ask", {"question": "那过期了呢？", "previous": full["context"]})
    require("P2" in follow["citations"], True)
    require(call("/api/ask", {"question": "兑换保温杯包邮吗？"})["answered"], False)
    call("/api/import", {"name": "parking.md", "text": "# 停车规则\n星光广场凭购物小票可免费停车三小时。"})
    first = call("/api/ask", {"question": "停车规则是什么？"})
    require("三小时" in first["answer"], True)
    call("/api/import", {"name": "parking.md", "text": "# 停车规则\n星光广场凭购物小票可免费停车两小时。"})
    second = call("/api/ask", {"question": "停车规则是什么？"})
    require("两小时" in second["answer"] and "三小时" not in second["answer"], True)
    print("Full evidence, abstention, follow-up, import and document replacement passed.")


if __name__ == "__main__":
    with server() as client:
        verify(client)
    print("OK — isolated HTTP demo passed.")

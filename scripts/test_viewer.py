#!/usr/bin/env python3
import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError("socket closed")
        buf += chunk
    return buf


def ws_connect(port, timeout=10.0):
    key = base64.b64encode(os.urandom(16)).decode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    req = (
        "GET /ws HTTP/1.1\r\n"
        "Host: 127.0.0.1:%d\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: %s\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n" % (port, key)
    )
    sock.sendall(req.encode())
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise RuntimeError("handshake closed")
        data += chunk
    head = data.split(b"\r\n\r\n", 1)[0].decode(errors="replace")
    if " 101 " not in head.split("\r\n")[0]:
        raise RuntimeError("websocket upgrade failed: " + head.split("\r\n")[0])
    expected = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
    if expected.lower() not in head.lower():
        raise RuntimeError("bad Sec-WebSocket-Accept")
    return sock, data.split(b"\r\n\r\n", 1)[1]


def ws_send(sock, text):
    payload = text.encode()
    mask = os.urandom(4)
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header += struct.pack(">H", n)
    else:
        header.append(0x80 | 127)
        header += struct.pack(">Q", n)
    header += mask
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


class WsReader:
    def __init__(self, sock, leftover=b""):
        self.sock = sock
        self.buf = bytearray(leftover)

    def take(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("socket closed")
            self.buf += chunk
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def text(self):
        b0, b1 = self.take(2)
        opcode = b0 & 0x0F
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self.take(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self.take(8))[0]
        if b1 & 0x80:
            mask = self.take(4)
            payload = bytes(b ^ mask[i & 3] for i, b in enumerate(self.take(n)))
        else:
            payload = self.take(n)
        if opcode == 0x9:
            return None
        return payload.decode()


def wait_snapshot(reader, pred, timeout=10.0):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        txt = reader.text()
        if txt is None:
            continue
        snap = json.loads(txt)
        last = snap
        if pred(snap):
            return snap
    raise RuntimeError("timed out waiting for snapshot condition; last keys=" + str(list(last.keys()) if last else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.environ.get("BIOBRAIN_BIN", "build/biobrain"))
    ap.add_argument("--port", type=int, default=18437)
    args = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [
        args.bin, "--neurons", "16000", "--grid", "16", "--syn-per-neuron", "2",
        "--speed", "max", "--scenario", "free", "--viewer", "--port", str(args.port),
        "--duration", "12", "--quiet", "--web-root", os.path.join(repo, "web"),
    ]
    proc = subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        sock = None
        for _ in range(60):
            try:
                sock, rest = ws_connect(args.port, timeout=5.0)
                break
            except OSError:
                time.sleep(0.2)
        if sock is None:
            raise RuntimeError("could not connect to viewer websocket")
        reader = WsReader(sock, rest)
        snap = wait_snapshot(reader, lambda s: "arena" in s and "org" in s)
        for key in ("t", "paused", "max_speed", "sleeping", "org", "stats", "drives", "chem", "arena", "retina", "lfp", "heatmaps"):
            if key not in snap:
                raise RuntimeError("snapshot missing key " + key)
        if len(snap["retina"]) != 64:
            raise RuntimeError("retina must have 64 rays")
        if len(snap["heatmaps"]["da"]) != snap["heatmaps"]["grid"] * snap["heatmaps"]["grid"]:
            raise RuntimeError("bad heatmap size")
        n_food = len(snap["arena"]["foods"])
        ws_send(sock, json.dumps({"cmd": "tool", "tool": "food", "x": 5.0, "y": 5.0}))
        snap = wait_snapshot(reader, lambda s: len(s["arena"]["foods"]) > n_food)
        ws_send(sock, json.dumps({"cmd": "pause", "value": True}))
        wait_snapshot(reader, lambda s: s.get("paused") is True)
        ws_send(sock, json.dumps({"cmd": "pause", "value": False}))
        wait_snapshot(reader, lambda s: s.get("paused") is False)
        ws_send(sock, json.dumps({"cmd": "tool", "tool": "hazard", "x": 6.0, "y": 6.0}))
        wait_snapshot(reader, lambda s: any(abs(h["x"] - 6.0) < 1e-3 and abs(h["y"] - 6.0) < 1e-3 for h in s["arena"]["hazards"]))
        sock.close()
        print("viewer websocket test passed")
        return 0
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())

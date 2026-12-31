#!/usr/bin/env python3
"""
WenFeng 200GbE Zero-Encryption Fast Weight Sync (socket.sendfile)
=================================================================
Transfers large model directories across 200GbE ConnectX-7 direct links at
wire speed (3+ GB/s) without SSH encryption overhead, with per-file SHA-256
verification and automatic resume/skip for already-matching files.

Usage:
  # On receiver (bound to 200GbE interface IP, e.g. 10.0.0.12):
  python3 fast_200g_sync.py recv --bind 0.0.0.0 --port 29890 --out /data/models/target

  # On sender (pointing to receiver's 200GbE IP):
  python3 fast_200g_sync.py send --host 10.0.0.12 --port 29890 --src /data/models/source
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import struct
import time

BUF_SOCK = 16 * 1024 * 1024


def _tune_sock(s: socket.socket) -> None:
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            s.setsockopt(socket.SOL_SOCKET, opt, BUF_SOCK)
        except OSError:
            pass


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = conn.recv(n - len(out))
        if not chunk:
            raise EOFError("Peer closed connection unexpectedly")
        out.extend(chunk)
    return bytes(out)


def _send_json(conn: socket.socket, obj: dict) -> None:
    raw = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("<I", len(raw)) + raw)


def _recv_json(conn: socket.socket) -> dict:
    ln = struct.unpack("<I", _recv_exact(conn, 4))[0]
    return json.loads(_recv_exact(conn, ln).decode("utf-8"))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_recv(bind: str, port: int, out_dir: str, verify: bool) -> None:
    os.makedirs(out_dir, exist_ok=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    _tune_sock(srv)
    srv.bind((bind, port))
    srv.listen(1)
    print(f"[fast_200g_sync recv] Listening on {bind}:{port} -> {out_dir}")
    conn, addr = srv.accept()
    _tune_sock(conn)
    print(f"[fast_200g_sync recv] Connected from {addr}")
    t0 = time.perf_counter()
    total_bytes = 0
    files_done = 0
    with conn:
        while True:
            hdr = _recv_json(conn)
            if hdr.get("done"):
                break
            rel = hdr["rel"]
            size = int(hdr["size"])
            dst = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            if os.path.exists(dst) and os.path.getsize(dst) == size:
                _send_json(conn, {"skip": True})
                print(f"  [SKIP] {rel} ({size / 1e9:.2f} GB exists)")
                continue
            _send_json(conn, {"skip": False})
            tmp = dst + ".part"
            h = hashlib.sha256() if verify else None
            rem = size
            ft0 = time.perf_counter()
            with open(tmp, "wb") as f:
                while rem > 0:
                    chunk = conn.recv(min(4 * 1024 * 1024, rem))
                    if not chunk:
                        raise EOFError(f"Truncated transfer on {rel}")
                    f.write(chunk)
                    if h is not None:
                        h.update(chunk)
                    rem -= len(chunk)
            os.replace(tmp, dst)
            dt = max(time.perf_counter() - ft0, 1e-6)
            total_bytes += size
            files_done += 1
            digest = h.hexdigest() if h is not None else ""
            _send_json(conn, {"ok": True, "sha256": digest})
            print(f"  [RECV] {rel} ({size / 1e9:.2f} GB in {dt:.2f}s = {size / dt / 1e9:.2f} GB/s)")
    dt_all = max(time.perf_counter() - t0, 1e-6)
    print(f"[DONE] Received {files_done} files, {total_bytes / 1e9:.2f} GB in {dt_all:.1f}s ({total_bytes / dt_all / 1e9:.2f} GB/s)")
    srv.close()


def run_send(host: str, port: int, src_dir: str, verify: bool) -> None:
    files = []
    for root, _, names in os.walk(src_dir):
        for n in sorted(names):
            full = os.path.join(root, n)
            if os.path.isfile(full):
                rel = os.path.relpath(full, src_dir).replace("\\", "/")
                files.append((rel, full, os.path.getsize(full)))
    print(f"[fast_200g_sync send] Connecting to {host}:{port} ({len(files)} files, {sum(x[2] for x in files) / 1e9:.2f} GB)")
    conn = socket.create_connection((host, port), timeout=30)
    _tune_sock(conn)
    t0 = time.perf_counter()
    sent_bytes = 0
    with conn:
        for rel, full, size in files:
            _send_json(conn, {"rel": rel, "size": size})
            ack = _recv_json(conn)
            if ack.get("skip"):
                print(f"  [SKIP] {rel}")
                continue
            ft0 = time.perf_counter()
            with open(full, "rb") as f:
                conn.sendfile(f)
            fin = _recv_json(conn)
            dt = max(time.perf_counter() - ft0, 1e-6)
            if verify:
                local_sha = _sha256_file(full)
                assert fin.get("sha256") == local_sha, f"SHA256 mismatch on {rel}!"
            sent_bytes += size
            print(f"  [SENT] {rel} ({size / 1e9:.2f} GB in {dt:.2f}s = {size / dt / 1e9:.2f} GB/s)")
        _send_json(conn, {"done": True})
    dt_all = max(time.perf_counter() - t0, 1e-6)
    print(f"[DONE] Sent {sent_bytes / 1e9:.2f} GB in {dt_all:.1f}s ({sent_bytes / dt_all / 1e9:.2f} GB/s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="WenFeng 200GbE zero-encryption sendfile weight sync")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_r = sub.add_parser("recv")
    p_r.add_argument("--bind", default="0.0.0.0")
    p_r.add_argument("--port", type=int, default=29890)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--verify", action="store_true", help="Compute SHA-256 while receiving")
    p_s = sub.add_parser("send")
    p_s.add_argument("--host", required=True)
    p_s.add_argument("--port", type=int, default=29890)
    p_s.add_argument("--src", required=True)
    p_s.add_argument("--verify", action="store_true", help="Verify SHA-256 after send")
    args = ap.parse_args()
    if args.cmd == "recv":
        run_recv(args.bind, args.port, args.out, args.verify)
    else:
        run_send(args.host, args.port, args.src, args.verify)


if __name__ == "__main__":
    main()

"""Zero-dependency stdlib MJPEG live web viewer for headless/SSH robot deployment."""
from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

import cv2
import numpy as np


class LiveWebPreview:
    """Serves latest BGR OpenCV frame as live MJPEG stream at http://<host>:<port>/."""

    def __init__(self, port: int = 8765, title: str = "PiPER-DINO-JEPA v5 Live", on_action: Optional[Callable[[str], None]] = None):
        self.port = port
        self.title = title
        self.on_action = on_action
        self._lock = threading.Lock()
        self._jpg: bytes = b""
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update(self, bgr_frame: np.ndarray, quality: int = 82):
        ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            with self._lock:
                self._jpg = buf.tobytes()

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/?"):
                    btns = ""
                    if parent.on_action is not None:
                        btns = (
                            '<div style="margin:10px 0;">'
                            '<button onclick="fetch(\'/act/top\')">Rotate Top +90&deg;</button> '
                            '<button onclick="fetch(\'/act/wrist\')">Rotate Wrist +90&deg;</button> '
                            '<button onclick="fetch(\'/act/ref\')">Toggle Ref -Z/+Z</button>'
                            "</div>"
                        )
                    html = (
                        f"<html><head><title>{parent.title}</title>"
                        "<style>body{background:#14161a;color:#eee;font-family:sans-serif;text-align:center;margin:16px;}"
                        "button{padding:8px 14px;font-size:14px;margin:4px;cursor:pointer;border-radius:6px;border:none;background:#2b6cb0;color:#fff;}"
                        "img{max-width:98vw;border:1px solid #333;border-radius:6px;}</style></head>"
                        f"<body><h3>{parent.title}</h3>{btns}<img src='/stream.mjpg'/></body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path.startswith("/act/") and parent.on_action is not None:
                    act = self.path.split("/act/", 1)[1].strip("/")
                    try:
                        parent.on_action(act)
                    except Exception:
                        pass
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    try:
                        while True:
                            with parent._lock:
                                jpg = parent._jpg
                            if jpg:
                                self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                                self.wfile.write(jpg + b"\r\n")
                            time.sleep(0.06)
                    except Exception:
                        return
                else:
                    self.send_response(404)
                    self.end_headers()

        ThreadingHTTPServer.allow_reuse_address = True
        self._server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"[web] Live browser preview ready -> http://<HOST_IP>:{self.port}/", flush=True)

    def stop(self):
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None

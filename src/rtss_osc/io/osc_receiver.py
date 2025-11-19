"""OSC receiver utilities with a python-osc fallback."""
from __future__ import annotations

import json
import queue
import socket
import threading
from typing import Optional, Tuple

try:  # pragma: no cover - optional dependency
    from pythonosc import dispatcher as _dispatcher
    from pythonosc import osc_server as _osc_server
except Exception:  # pragma: no cover - optional dependency
    _dispatcher = None
    _osc_server = None


class OscReceiver:
    """Receive OSC-like messages and expose them via a queue."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self.port = port
        self.queue: queue.Queue[Tuple[str, tuple]] = queue.Queue()
        self._stop = threading.Event()

        if _dispatcher and _osc_server:
            disp = _dispatcher.Dispatcher()
            disp.set_default_handler(self._handle_osc)
            self._server = _osc_server.ThreadingOSCUDPServer((host, port), disp)
            self.port = self._server.server_address[1]
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._socket: Optional[socket.socket] = None
        else:
            self._server = None
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.bind((host, port))
            self.port = self._socket.getsockname()[1]
            self._thread = threading.Thread(target=self._serve_udp, daemon=True)

    def _handle_osc(self, address, *args):
        self.queue.put((address, args))

    def _serve_udp(self):
        while not self._stop.is_set():
            try:
                data, _ = self._socket.recvfrom(8192)
                try:
                    msg = json.loads(data.decode("utf-8"))
                    self.queue.put((msg.get("address", ""), (msg.get("value"),)))
                except Exception:
                    continue
            except OSError:
                break

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
        self._thread.join(timeout=1.0)

    def get_message(self, timeout: Optional[float] = None) -> Optional[Tuple[str, tuple]]:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None


def create_receiver(host: str = "127.0.0.1", port: int = 0) -> OscReceiver:
    """Convenience factory."""

    return OscReceiver(host=host, port=port)

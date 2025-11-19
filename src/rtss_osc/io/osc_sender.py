"""Lightweight OSC sender with an optional python-osc dependency."""
from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from typing import Optional

try:  # pragma: no cover - optional dependency
    from pythonosc.udp_client import SimpleUDPClient as _OscClient
except Exception:  # pragma: no cover - optional dependency
    _OscClient = None


@dataclass
class SimpleOscClient:
    """Unified OSC sender that falls back to JSON-over-UDP when python-osc is missing."""

    address: str = "127.0.0.1"
    port: int = 8000

    def __post_init__(self):
        if _OscClient is not None:
            self._client: Optional[_OscClient] = _OscClient(self.address, self.port)
            self._socket: Optional[socket.socket] = None
        else:
            self._client = None
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._target = (self.address, self.port)

    def send_message(self, address: str, value):
        if self._client is not None:
            self._client.send_message(address, value)
            return

        payload = json.dumps({"address": address, "value": value}).encode("utf-8")
        self._socket.sendto(payload, self._target)

    def close(self):
        if self._socket is not None:
            try:
                self._socket.close()
            finally:
                self._socket = None


def create_osc_client(address: str = "127.0.0.1", port: int = 8000) -> SimpleOscClient:
    """Factory helper to mirror python-osc's API."""

    return SimpleOscClient(address=address, port=port)

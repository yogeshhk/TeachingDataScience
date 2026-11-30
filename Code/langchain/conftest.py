"""Test setup for the LangChain examples: put this folder on sys.path and block the network."""
import os
import socket
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

_real_connect = socket.socket.connect


def _guarded_connect(self, address, *args, **kwargs):
    # asyncio on Windows builds its self-pipe with a loopback socket pair on an ephemeral port: allow only that.
    if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1") and address[1] >= 49152:
        return _real_connect(self, address, *args, **kwargs)
    raise OSError(f"network disabled in tests: {address!r}")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every test is offline: any attempt to reach a server (including a local LLM server) fails loudly."""
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")

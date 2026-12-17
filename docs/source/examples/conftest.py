"""Pytest configuration for running the example notebooks with nbmake."""

from __future__ import annotations

import os
import sys
import tempfile
import uuid

import jupyter_client
from traitlets import default


class IPCKernelManager(jupyter_client.AsyncKernelManager):
    """Kernel manager that reaches its kernel through Unix sockets, not TCP ports."""

    @default("transport")
    def _default_transport(self) -> str:
        return "ipc"

    @default("ip")
    def _default_ip(self) -> str:
        # Sockets are files "<ip>-<n>"; an absolute per-kernel stem resolves the same
        # from the kernel's directory, and is short to fit macOS's 104-byte socket paths
        return os.path.join(tempfile.gettempdir(), f"kernel-{uuid.uuid4().hex[:8]}")


def pytest_configure() -> None:
    if sys.platform != "win32":
        # Parallel workers race for the free TCP ports a kernel is handed
        # (jupyter/jupyter_client#487); nbclient looks this name up per notebook
        jupyter_client.AsyncKernelManager = IPCKernelManager

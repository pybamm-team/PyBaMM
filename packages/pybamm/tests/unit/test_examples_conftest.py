from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import jupyter_client
import nbformat
import pytest
from nbclient import NotebookClient

EXAMPLES_CONFTEST = Path(__file__).parents[4] / "docs/source/examples/conftest.py"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows kernels stay on tcp")
class TestExampleNotebookKernels:
    def test_nbclient_starts_kernels_over_ipc(self, monkeypatch):
        # Recording the current class makes monkeypatch restore it after the hook
        monkeypatch.setattr(
            jupyter_client, "AsyncKernelManager", jupyter_client.AsyncKernelManager
        )
        spec = importlib.util.spec_from_file_location(
            "examples_conftest_under_test", EXAMPLES_CONFTEST
        )
        conftest = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conftest)

        conftest.pytest_configure()
        notebook = nbformat.v4.new_notebook()
        kernel_manager = NotebookClient(notebook).create_kernel_manager()

        assert kernel_manager.transport == "ipc"
        assert os.path.isabs(kernel_manager.ip)

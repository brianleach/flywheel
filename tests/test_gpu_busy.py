"""GPU work refuses to start while another program holds GPU memory."""

import os
import subprocess
from types import SimpleNamespace

import pytest

from flywheel import backends, preflight
from flywheel.backends import CudaBackend, TorchBackend
from flywheel.registry import BASE
from flywheel.rl_signal import Sampling, check_signal
from flywheel.stages import gate as gate_module
from flywheel.stages.collect import collect
from flywheel.stages.label import label
from flywheel.stages.train import train

DEAD_PID = 2**22 + 1  # above the largest pid Linux hands out


def hold_gpu(pid, used):
    process = backends.KFD_PROCESSES / str(pid)
    process.mkdir(parents=True)
    (process / "vram_1").write_text(f"{used}\n")


@pytest.fixture
def busy(ctx, monkeypatch):
    """A labeled dataset, and this test process holding the GPU."""
    monkeypatch.setattr(preflight, "ollama_loaded", lambda: [])
    monkeypatch.setattr(preflight, "power_profile", lambda: "balanced")
    monkeypatch.setattr(gate_module, "ModelServer", lambda *a: pytest.fail("started a model"))
    collect(ctx)
    label(ctx)
    hold_gpu(os.getpid(), 4096)
    return ctx


def test_rocm_lists_only_processes_that_hold_memory(make_config):
    hold_gpu(30, 4096)
    hold_gpu(4, 1)
    hold_gpu(5, 0)
    assert TorchBackend(make_config()).gpu_pids() == [4, 30]


def test_cuda_asks_nvidia_smi(make_config, monkeypatch):
    done = SimpleNamespace(stdout="812\n77\n812\n")
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: done)
    assert CudaBackend(make_config()).gpu_pids() == [77, 812]


def test_cuda_without_nvidia_smi_reports_nothing(make_config, monkeypatch):
    def missing(command, **kwargs):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(subprocess, "run", missing)
    assert CudaBackend(make_config()).gpu_pids() == []


def test_a_process_that_has_exited_does_not_count():
    backend = SimpleNamespace(gpu_pids=lambda: [DEAD_PID, os.getpid()])
    (user,) = preflight.gpu_users(backend)
    assert user.endswith(f"(pid {os.getpid()})")


def test_train_refuses_a_busy_gpu(busy):
    with pytest.raises(RuntimeError, match="train preflight: the GPU is in use by"):
        train(busy)


def test_the_gate_refuses_a_busy_gpu(busy):
    evals = gate_module.load_eval(busy.config, busy.task)
    with pytest.raises(RuntimeError, match="the GPU is in use by"):
        gate_module.generate(busy, BASE, evals)


def test_rl_signal_refuses_a_busy_gpu(busy):
    with pytest.raises(RuntimeError, match="the GPU is in use by"):
        check_signal(busy, BASE, Sampling())

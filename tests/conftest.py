"""Test-suite plumbing.

* Any test that hits ``NotImplementedError`` is reported as SKIPPED ("not
  implemented yet: ...") instead of failing, so the suite is green from day one
  and each test switches on by itself once you implement what it needs.
  Run ``pytest --strict-impl`` to see those as failures instead.
* ``@pytest.mark.gpu`` tests skip without CUDA; ``multigpu`` needs 2 GPUs.
* ``@pytest.mark.real_weights`` tests download real checkpoints; they run only
  with ``NANOSERVE_REAL_WEIGHTS=1`` (model via ``NANOSERVE_MODEL``).
* A per-milestone progress table prints at the end of every run.
"""

from __future__ import annotations

import os
from collections import defaultdict

import pytest
import torch

MILESTONES = {
    "m1": "M1 model + HF parity",
    "m2": "M2 pre-training",
    "m3": "M3 distributed training (DDP)",
    "m4": "M4 engine (KV, paging, batching)",
    "m5": "M5 Triton kernels",
    "m6": "M6 spec decoding + quant",
    "m7": "M7 tensor parallel",
    "m8": "M8 SFT",
    "m9": "M9 RL (GRPO)",
    "m10": "M10 bench + writeup",
}


def pytest_addoption(parser):
    parser.addoption(
        "--strict-impl",
        action="store_true",
        default=False,
        help="treat NotImplementedError as a failure instead of a skip",
    )


def pytest_collection_modifyitems(config, items):
    has_cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if has_cuda else 0
    real = os.environ.get("NANOSERVE_REAL_WEIGHTS") == "1"
    for item in items:
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(pytest.mark.skip(reason="needs CUDA"))
        if "multigpu" in item.keywords and n_gpu < 2:
            item.add_marker(pytest.mark.skip(reason="needs >= 2 CUDA GPUs"))
        if "real_weights" in item.keywords and not real:
            item.add_marker(pytest.mark.skip(reason="set NANOSERVE_REAL_WEIGHTS=1 to run"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if (
        call.excinfo is not None
        and call.excinfo.errisinstance(NotImplementedError)
        and not item.config.getoption("--strict-impl")
    ):
        msg = str(call.excinfo.value) or "NotImplementedError"
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, f"not implemented yet: {msg}")
        item.user_properties.append(("not_implemented", True))
    if rep.when == "call" or (rep.when == "setup" and rep.outcome != "passed"):
        ms = [m for m in MILESTONES if m in item.keywords]
        status = rep.outcome
        if (
            status == "skipped"
            and isinstance(rep.longrepr, tuple)
            and "not implemented" in str(rep.longrepr[2])
        ):
            status = "todo"
        for m in ms:
            _PROGRESS[m][status] += 1


_PROGRESS: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _PROGRESS:
        return
    tr = terminalreporter
    tr.section("nanoserve milestone progress")
    tr.write_line(f"{'milestone':<36}{'passed':>8}{'failed':>8}{'todo':>8}{'skipped':>9}")
    for m, title in MILESTONES.items():
        c = _PROGRESS.get(m)
        if not c:
            continue
        tr.write_line(f"{title:<36}{c['passed']:>8}{c['failed']:>8}{c['todo']:>8}{c['skipped']:>9}")
    tr.write_line("todo = hit NotImplementedError; skipped = needs GPU / real weights")


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(params=["llama", "qwen2"])
def tiny_hf(request):
    """(hf_model, nanoserve ModelConfig) for a tiny random Llama-3-style or Qwen2 model."""
    from nanoserve.reference.tiny import make_tiny_hf_model

    return make_tiny_hf_model(request.param, seed=0)


@pytest.fixture
def tiny_llama():
    from nanoserve.reference.tiny import make_tiny_hf_model

    return make_tiny_hf_model("llama", seed=0)


@pytest.fixture
def cuda():
    return torch.device("cuda")

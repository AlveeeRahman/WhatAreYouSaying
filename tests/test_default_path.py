"""The original function does not change: with none of the options added in 1.0.0, `ways explain` on
main's test clip writes the same bytes as main at a467fc8 (0.4.1), with the white-box backend and with
the black-box one, on the CPU and on the GPU.

Main's package is taken from the git history with `git archive` into a temporary folder. Both versions
run in subprocesses under the same interpreter, one after the other, with the same environment. The
black-box runs talk to one mock server started from main's code (tests/mock_server.py, unchanged since
0.4.1), so the server is the same for both. The wall time of a run (`seconds`) differs between any two
runs, so each run's process freezes the clock that `ways.attribution` reads before it starts the CLI:
`time.time()` there returns 0.0, the package code is unchanged, and `seconds` is 0.0 in both runs. Every
file each run writes and everything it prints to stdout are compared byte for byte, `seconds` included. stderr holds only library messages (transformers warnings and a
weight-loading progress bar that prints its speed) and is not compared. The black-box run draws no figure,
because main's figure code refuses that clip's word labels as overlapping (LayoutError).

Needs the git history, the cached weights of whisper-base and whisper-tiny, AADD and the test clip from
the data folder (WAYS_DATA, or WAYS_TEST_CLIP). Run with `make test-default-path`."""
import json
import os
import socket
import subprocess
import sys
import tarfile
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.slow]
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MAIN = os.environ.get("WAYS_MAIN_REF", "a467fc8")
DATA = Path(os.environ.get("WAYS_DATA") or HERE.parents[1] / "ways-data")
CLIP = Path(os.environ.get("WAYS_TEST_CLIP") or DATA / "audio/id10288_FIxC_PNJNkc_00003.wav")
FROZEN_CLOCK = """
import runpy, sys, time, types
import ways.attribution
clock = types.ModuleType("time")
clock.__dict__.update(vars(time))
clock.time = lambda: 0.0
ways.attribution.time = clock
runpy.run_module("ways.cli", run_name="__main__", alter_sys=True)
"""
CASES = {"white-box": ["--aadd", "--figure"], "black-box": ["--backend", "openai-compat", "--model", "openai/whisper-tiny"]}


def _main_tree(tmp):
    """main's `ways` package at MAIN, unpacked from the git history."""
    try:
        blob = subprocess.run(["git", "-C", str(REPO), "archive", MAIN, "ways"], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"the git history with {MAIN} is not available")
    out = tmp / "code-main"
    with tarfile.open(fileobj=BytesIO(blob)) as t:
        t.extractall(out, filter="data")
    return out


def _env(code, device):
    env = dict(os.environ, PYTHONPATH=str(code), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _server(main, device):
    port = _free_port()
    proc = subprocess.Popen([sys.executable, str(HERE / "mock_server.py"), str(port)], env=_env(main, device), cwd=str(main),
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for _ in range(240):
        line = proc.stdout.readline()
        if "mock server on" in line:
            return proc, f"http://127.0.0.1:{port}/v1"
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    proc.terminate()
    pytest.skip("the mock server did not start (whisper-tiny weights not cached?)")


def _run(code, out, args, device):
    """One `ways explain` run with the package in `code` and the frozen clock. Returns its stdout bytes."""
    probe = subprocess.run([sys.executable, "-c", "import ways; print(ways.__file__)"], env=_env(code, device), cwd=str(code),
                           capture_output=True, text=True, check=True)
    assert Path(probe.stdout.strip()).resolve().is_relative_to(Path(code).resolve()), probe.stdout
    r = subprocess.run([sys.executable, "-c", FROZEN_CLOCK, "explain", str(CLIP), "--out", str(out), *args], env=_env(code, device),
                       cwd=str(code), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    return r.stdout


def _fields(a, b, prefix=""):
    """The leaves where two JSON values differ, as 'path: a != b'."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{prefix}{k}: only in one run" for k in sorted(set(a) ^ set(b))]
        for k in a:
            if k in b:
                out += _fields(a[k], b[k], f"{prefix}{k}.")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b, strict=True)) for x in _fields(u, v, f"{prefix}{i}.")]
    both_nan = isinstance(a, float) and isinstance(b, float) and a != a and b != b
    return [] if a == b or both_nan else [f"{prefix.rstrip('.')}: {a!r} != {b!r}"]


def _explain_difference(name, pa, pb):
    """Where two output files differ, field by field for JSON and npz."""
    if name.endswith(".json"):
        return _fields(json.loads(pa.read_text()), json.loads(pb.read_text()))
    if name.endswith(".npz"):
        za, zb = np.load(pa), np.load(pb)
        out = [f"array {k}: only in one run" for k in sorted(set(za.files) ^ set(zb.files))]
        for k in za.files:
            if k == "meta" and k in zb.files:
                out += [f"meta.{x}" for x in _fields(json.loads(str(za[k])), json.loads(str(zb[k])))]
            elif k in zb.files and za[k].tobytes() != zb[k].tobytes():
                d = np.abs(za[k].astype(float) - zb[k].astype(float))
                out.append(f"array {k}: {int((d > 0).sum())} values differ, largest by {float(np.nanmax(d)):.3g}")
        return out or ["same arrays and meta, different zip bytes"]
    return ["the bytes differ"]


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_default_path_is_byte_identical_to_main(tmp_path, case, device):
    import torch

    if not CLIP.exists():
        pytest.skip("test clip not available")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    main = _main_tree(tmp_path)
    args = list(CASES[case])
    server = None
    if case == "black-box":
        server, url = _server(main, device)
        args += ["--base-url", url]
    try:
        stdout = {side: _run(code, tmp_path / f"out-{side}", args, device) for side, code in (("main", main), ("branch", REPO))}
    finally:
        if server is not None:
            server.terminate()
    files = {side: sorted(p.name for p in (tmp_path / f"out-{side}").iterdir()) for side in stdout}
    assert files["main"] == files["branch"], files
    problems = [] if stdout["main"] == stdout["branch"] else [
        f"stdout: {a!r} != {b!r}" for a, b in zip(stdout["main"].splitlines(), stdout["branch"].splitlines(), strict=False) if a != b][:5]
    if stdout["main"] != stdout["branch"] and stdout["main"].count(b"\n") != stdout["branch"].count(b"\n"):
        problems.append("stdout: the number of printed lines differs")
    for name in files["main"]:
        pa, pb = tmp_path / "out-main" / name, tmp_path / "out-branch" / name
        if pa.read_bytes() != pb.read_bytes():
            problems += [f"{name}: {x}" for x in _explain_difference(name, pa, pb)]
    assert not problems, "the default path differs from main:\n  " + "\n  ".join(problems)

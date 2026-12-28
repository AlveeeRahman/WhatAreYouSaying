import builtins
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/ayl"))

pytest.importorskip("silero_vad")

from ayl import live


def no_writes_or_network(monkeypatch):
    real_open = builtins.open

    def guarded(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            raise AssertionError(f"AYL tried to write {file}")
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded)

    def no_socket(*a, **k):
        raise AssertionError("AYL tried to open a network connection")

    monkeypatch.setattr(socket, "socket", no_socket)
    monkeypatch.setattr(np, "save", lambda *a, **k: (_ for _ in ()).throw(AssertionError("np.save")))


def test_session_with_a_planted_delay_saves_nothing(monkeypatch):
    import sim_stream

    s = sim_stream.SimStream(np.random.default_rng(5), probe="three", latency_shift=0.25, rounds=8)
    no_writes_or_network(monkeypatch)
    rep = live.run_session(s.ask, s.capture, rounds=8, seed=5, pick=lambda: "three", do_explain=True, pause=None)
    assert rep.result.primary().d > 0.5
    assert rep.ranking[0][0] == "three"
    assert rep.explanation["after"]["timing"]["latency"] == pytest.approx(0.0, abs=0.3)
    measured = [t.latency for t in rep.trials]
    true = [lat for _, lat in s.true]
    assert np.median(np.abs(np.array(measured) - np.array(true))) < 0.015


def test_report_has_no_verdict(capsys):
    import sim_stream

    s = sim_stream.SimStream(np.random.default_rng(6), rounds=4)
    rep = live.run_session(s.ask, s.capture, rounds=4, seed=6, pick=lambda: "two", pause=None)
    live.print_report(rep)
    out = capsys.readouterr().out.lower()
    assert "nothing from this session was saved" in out
    for w in ("is lying", "liar", "deceptive", "truthful", "guilty"):
        assert w not in out


def test_microphone_pipe_in_real_time():
    gen = (
        "import sys,time,numpy as np\n"
        "sr=16000;t=np.arange(int(0.3*sr))/sr\n"
        "tone=(0.3*np.sin(2*np.pi*150*t)*32767).astype('<i2').tobytes();sil=np.zeros(int(0.7*sr),'<i2').tobytes()\n"
        "for _ in range(4):\n"
        "  for chunk in (sil,tone):\n"
        "    for i in range(0,len(chunk),320):\n"
        "      sys.stdout.buffer.write(chunk[i:i+320]);sys.stdout.buffer.flush();time.sleep(0.01)\n"
    )
    mic = live.Microphone(cmd=[sys.executable, "-c", gen])
    try:
        x = mic.take(0, int(2.0 * live.SR))
        mic.forget(int(1.0 * live.SR))
        y = mic.take(int(1.0 * live.SR), int(2.0 * live.SR))
    finally:
        mic.close()
    assert len(x) == 2 * live.SR and np.allclose(x[live.SR :], y)
    assert mic.parts == []

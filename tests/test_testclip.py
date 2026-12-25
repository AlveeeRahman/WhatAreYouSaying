"""The noisy test clip: repeatable, at the levels asked for, with every part where the manifest says."""
import hashlib
import json

import numpy as np
import pytest

from ways.testclip import SR, main, make_clip, split_point


def _speech(seconds=6.0, dip=(2.4, 2.6)):
    t = np.arange(int(seconds * SR)) / SR
    x = 0.2 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    x[(t >= dip[0]) & (t < dip[1])] *= 0.01
    return x.astype(np.float32)


def test_same_seed_same_clip_other_seed_other_noise():
    a, ma = make_clip(_speech(), seed=1)
    b, mb = make_clip(_speech(), seed=1)
    c, _ = make_clip(_speech(), seed=2)
    assert np.array_equal(a, b) and ma == mb and not np.array_equal(a, c)


def test_the_speech_is_cut_at_its_quiet_frame_and_the_parts_add_up():
    speech = _speech()
    assert 2.4 <= split_point(speech) / SR <= 2.6
    clip, m = make_clip(speech, gap_s=5.0, burst_s=0.5)
    kinds = [p["kind"] for p in m["parts"]]
    assert kinds == ["speech", "gap (room)", "burst", "speech"]
    gap, bur = m["parts"][1], m["parts"][2]
    assert abs(gap["end_s"] - gap["start_s"] - 5.0) < 1e-9 and gap["start_s"] < bur["start_s"] < bur["end_s"] < gap["end_s"]
    assert abs((bur["start_s"] + bur["end_s"]) / 2 - (gap["start_s"] + gap["end_s"]) / 2) < 1e-3
    assert abs(m["duration_s"] - 11.0) < 1e-9 and len(clip) == int(11.0 * SR)


def test_background_noise_is_at_the_snr_asked_for():
    speech = 0.5 * _speech()
    quiet, m0 = make_clip(speech, seed=5, snr_db=None, burst_s=0.0)
    noisy, m1 = make_clip(speech, seed=5, snr_db=10.0, burst_s=0.0)
    assert m0["gain"] == m1["gain"] == 1.0
    noise = noisy - quiet
    measured = 20 * np.log10(m1["speech_rms"] / np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    assert abs(measured - 10.0) < 0.05


def test_a_silent_gap_is_digital_silence():
    clip, m = make_clip(_speech(), snr_db=None, fill="silence", burst_s=0.0, gap_s=3.0)
    g = m["parts"][1]
    assert not clip[int(round(g["start_s"] * SR)):int(round(g["end_s"] * SR))].any()
    with pytest.raises(ValueError):
        make_clip(_speech(), fill="cough")
    with pytest.raises(ValueError):
        make_clip(_speech(), gap_s=1.0, burst_s=2.0)


def test_command_line_writes_the_clip_and_a_manifest_with_hashes(tmp_path, capsys):
    import soundfile as sf

    src = tmp_path / "speech.wav"
    sf.write(src, _speech(), 22050)
    main([str(src), str(tmp_path / "out/test.wav"), "--gap", "4", "--snr", "none"])
    m = json.loads((tmp_path / "out/test.json").read_text())
    assert m["snr_db"] is None and m["speech_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert m["clip_sha256"] == hashlib.sha256((tmp_path / "out/test.wav").read_bytes()).hexdigest()
    assert sf.info(tmp_path / "out/test.wav").samplerate == SR and "gap (room)" in capsys.readouterr().out

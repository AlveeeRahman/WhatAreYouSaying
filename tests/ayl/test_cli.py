from ayl import __version__
from ayl.cli import main


def test_info_runs(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "writes no audio" in out


def test_version():
    assert __version__.startswith("0.1")

from ayl import __version__
from ayl.cli import main


def test_info_runs(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "writes no audio" in out


def test_version():
    assert __version__.startswith("0.1")


def test_ways_ayl_runs_the_ayl_commands(capsys):
    from ways.cli import main as ways_main

    assert ways_main(["ayl", "info"]) == 0
    assert "keeps audio in memory only" in capsys.readouterr().out

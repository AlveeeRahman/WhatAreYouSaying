"""The `ayl` command."""

import argparse
import sys

from ayl import __version__


def build_parser():
    p = argparse.ArgumentParser(
        prog="ayl",
        description="Within-speaker voice and timing measures for a spoken concealed-information test. A research tool: "
        "it reports differences with their uncertainty, never a verdict, and saves nothing by default.",
    )
    p.add_argument("--version", action="version", version=f"ayl {__version__}")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("info", help="show what AYL measures and what it keeps")
    return p


INFO = """AYL measures, for each spoken answer: the time from the question to the voice, the answer's length,
filled-pause candidates, pitch against the speaker's own median and loudness within the session. It compares the
answers to one item with the answers to matched items from the same speaker.

It keeps audio in memory only. It writes no audio, no transcript and no log, and runs no network call."""


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "info":
        print(INFO)
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The `ayl` command."""

import argparse
import sys

from ayl import __version__


def build_parser():
    p = argparse.ArgumentParser(
        prog="ayl",
        epilog="The same commands run as `ways ayl ...`. Python: `from ayl.live import card_test`.",
        description="Within-speaker voice and timing measures for a spoken concealed-information test. A research tool: "
        "it reports differences with their uncertainty, never a verdict, and saves nothing by default.",
    )
    p.add_argument("--version", action="version", version=f"ayl {__version__}")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("info", help="show what AYL measures and what it keeps")
    c = sub.add_parser("card-test", help="run the spoken card test from the microphone, in memory, saving nothing")
    c.add_argument("--rounds", type=int, default=20, help="how many times each card is asked about (default 20)")
    c.add_argument("--seed", type=int, default=None, help="seed for the question order (default: from the clock)")
    c.add_argument("--device", default=None, help="ALSA capture device for arecord, for example hw:1,0")
    c.add_argument("--no-explain", action="store_true", help="skip the edit-based explanation")
    c.add_argument("--summary-out", default=None, help="write numbers only (no audio, no transcript) to this file")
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
    if args.command == "card-test":
        from ayl.live import card_test

        card_test(rounds=args.rounds, seed=args.seed, device=args.device, do_explain=not args.no_explain, summary_out=args.summary_out)
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

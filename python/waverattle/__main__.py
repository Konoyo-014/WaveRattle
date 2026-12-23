import argparse
import sys

from . import __version__
from .engine import WaveRattle, _find_binary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="waverattle", description="WaveRattle runtime information CLI")
    parser.add_argument("--version", action="store_true", help="Print package version and exit")
    parser.add_argument("command", nargs="?", default="info", choices=["info"], help="Command to run")
    args = parser.parse_args(argv)

    if args.version:
        print(f"waverattle {__version__}")
        return 0

    binary = _find_binary()
    with WaveRattle(binary_path=binary) as eng:
        caps = eng.ping()
    print(f"WaveRattle {__version__}")
    print(f"  binary: {binary}")
    print(f"  cuda:   {caps['cuda_available']}")
    print(f"  cudss:  {caps['cudss_available']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry point: ``cil <command>``."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_env(args: argparse.Namespace) -> int:
    from cil import manifest

    m = manifest.collect()
    if args.out:
        manifest.write(args.out, m)
    print(json.dumps(m, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cil", description="codec-in-the-loop benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env", help="print the environment manifest")
    p_env.add_argument("--out", help="also write the manifest to this path")
    p_env.set_defaults(func=_cmd_env)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

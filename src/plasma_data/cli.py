"""The ``plasma-data`` command: ``plasma-data runs register|search|fetch|open|table|publish``.

The locations default to the environment variables of :mod:`plasma_data.catalog`
(``PLASMA_DATA_CATALOG``, ``PLASMA_DATA_MIRROR``, ``PLASMA_DATA_REMOTE``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from plasma_data import catalog


def _value(text: str) -> Any:
    """Return a command-line value as JSON when it parses, else as the string."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _pairs(items: Sequence[str]) -> dict[str, Any]:
    """Return ``key=value`` items as a dict, the values read by :func:`_value`."""
    pairs = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"plasma-data: expected key=value, got {item!r}")
        pairs[key] = _value(value)
    return pairs


def _parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(prog="plasma-data")
    commands = parser.add_subparsers(dest="group", required=True)
    runs = commands.add_parser("runs", help="the catalogue of simulation runs")
    runs.add_argument("--catalog", help="the catalogue (PLASMA_DATA_CATALOG)")
    runs.add_argument("--mirror", help="the local mirror (PLASMA_DATA_MIRROR)")
    runs.add_argument(
        "--remote", help="rclone remote or directory (PLASMA_DATA_REMOTE)"
    )
    actions = runs.add_subparsers(dest="action", required=True)

    register = actions.add_parser("register", help="register a run directory")
    register.add_argument("run_dir")
    register.add_argument("--study", required=True)
    register.add_argument("--preset", required=True)
    register.add_argument("--param", nargs="*", default=[], metavar="KEY=VALUE")
    register.add_argument("--scalar", nargs="*", default=[], metavar="KEY=VALUE")
    register.add_argument("--code", nargs="*", default=[], metavar="NAME")
    register.add_argument("--command", help="the command that made the run")
    register.add_argument("--host", help="the machine or cluster")
    register.add_argument("--notes", default="")
    register.add_argument("--upload", action="store_true", help="copy to the remote")

    search = actions.add_parser("search", help="list the runs, filtered")
    search.add_argument("filters", nargs="*", metavar="KEY=VALUE")

    fetch = actions.add_parser("fetch", help="copy a run into the mirror")
    fetch.add_argument("run_id")

    open_ = actions.add_parser("open", help="show the datasets of a run")
    open_.add_argument("run_id")
    open_.add_argument("name", nargs="?")

    actions.add_parser("table", help="write the Parquet table")

    publish = actions.add_parser("publish", help="mark a run as published")
    publish.add_argument("run_id")
    publish.add_argument("doi")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``plasma-data`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments (default ``sys.argv[1:]``).

    Returns
    -------
    int
        The exit status.
    """
    args = _parser().parse_args(argv)
    places = {"catalog": args.catalog}
    try:
        if args.action == "register":
            record = catalog.register(
                args.run_dir,
                study=args.study,
                preset=args.preset,
                parameters=_pairs(args.param),
                scalars=_pairs(args.scalar),
                codes=args.code,
                command=args.command,
                host=args.host,
                notes=args.notes,
                remote=args.remote,
                upload=args.upload,
                **places,
            )
            print(record.run_id)
        elif args.action == "search":
            table = catalog.search(**places, **_pairs(args.filters))
            print(table.to_string(index=False))
        elif args.action in ("fetch", "open"):
            places.update(remote=args.remote, mirror=args.mirror)
            if args.action == "fetch":
                print(catalog.fetch(args.run_id, **places))
            else:
                opened = catalog.open(args.run_id, args.name, **places)
                datasets = opened if isinstance(opened, dict) else {args.name: opened}
                for name, ds in datasets.items():
                    print(f"{name}:\n{ds}\n")
        elif args.action == "table":
            print(catalog.build_table(args.catalog))
        else:
            record = catalog.publish(args.run_id, args.doi, **places)
            print(f"{record.run_id}: published, doi {record.doi}")
    except catalog.CatalogError as error:
        print(f"plasma-data: {error}", file=sys.stderr)
        return 1
    return 0

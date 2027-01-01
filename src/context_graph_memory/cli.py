"""Command-line interface for a local context graph."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from .audit import DEFAULT_STALE_DAYS, audit
from .graph import DIRECTIONS, MAX_HOPS
from .mcp import serve
from .pack import DEFAULT_BUDGET, DEFAULT_DECAY, DEFAULT_HOPS, build_pack
from .store import GraphStore

_WRITES = {"init", "add-entity", "link", "observe"}


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db", default=argparse.SUPPRESS, help="database (default memory.sqlite)"
    )
    parser.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="emit JSON"
    )


def _evidence(parser: argparse.ArgumentParser, *, entity: bool = False) -> None:
    parser.add_argument("--source", required=not entity, help="URI, document id or citation")
    parser.add_argument("--agent-id", help="agent recording the evidence")
    parser.add_argument("--excerpt", help="supporting source excerpt")
    parser.add_argument("--recorded-at", help="ISO 8601 ingestion time (default now)")
    if not entity:
        parser.add_argument("--confidence", type=float, default=1.0, help="number from 0 to 1")
        parser.add_argument(
            "--valid-from", help="inclusive ISO 8601 start (default recorded time)"
        )
        parser.add_argument("--valid-to", help="exclusive ISO 8601 end (default open)")
        parser.add_argument("--supersedes", type=int, help="id of the record being corrected")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-graph", description="Store, traverse and audit a temporal context graph."
    )
    _common(parser)
    parser.set_defaults(db="memory.sqlite", json=False)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text, description=help_text)
        _common(sub)
        return sub

    command("init", "Create a graph database or check an existing one.")

    entity = command("add-entity", "Register an entity or update its metadata.")
    entity.add_argument("key")
    entity.add_argument("--name", help="display name (default key)")
    entity.add_argument("--type", help="entity type")
    entity.add_argument("--attributes", help="JSON object of attributes")
    _evidence(entity, entity=True)

    link = command("link", "Record or correct a directed typed edge.")
    link.add_argument("subject")
    link.add_argument("relation")
    link.add_argument("target")
    link.add_argument(
        "--functional", action="store_true", help="declare relation single-valued"
    )
    _evidence(link)

    observe = command("observe", "Record or correct an observation about an entity or edge.")
    observe.add_argument("key", nargs="?", help="entity key (omit when using --edge)")
    observe.add_argument("predicate")
    observe.add_argument("value")
    observe.add_argument("--edge", "--edge-id", type=int, help="annotate this edge id")
    _evidence(observe)

    query = command("query", "Read an entity neighborhood or search literal text.")
    query.add_argument(
        "key", nargs="?", help="entity key (optional with --search and --direction both)"
    )
    query.add_argument("--search", help="case-insensitive substring")
    query.add_argument(
        "--history",
        "--include-history",
        action="store_true",
        help="include superseded, expired and future records",
    )

    pack = command("pack", "Build a token-budgeted context pack with citations.")
    pack.add_argument("seeds", nargs="+", help="seed entity keys")
    pack.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_BUDGET,
        help=f"maximum estimated tokens (default {DEFAULT_BUDGET})",
    )
    pack.add_argument(
        "--decay",
        type=float,
        default=DEFAULT_DECAY,
        help=f"per-hop multiplier in (0, 1] (default {DEFAULT_DECAY})",
    )

    check = command("audit", "Check for conflicts, drift and unused entities.")
    check.add_argument(
        "--stale-days",
        type=int,
        default=DEFAULT_STALE_DAYS,
        help=f"age threshold in days (default {DEFAULT_STALE_DAYS})",
    )
    check.add_argument(
        "--functional",
        action="append",
        default=[],
        metavar="RELATION",
        help="also check this single-valued relation (repeatable)",
    )
    for sub, default in ((query, 1), (pack, DEFAULT_HOPS)):
        sub.add_argument(
            "--direction",
            choices=DIRECTIONS,
            default="both",
            help="follow edges from subject to target (outgoing), in reverse (incoming), "
            "or both ways (default)",
        )
        sub.add_argument(
            "--hops",
            type=int,
            choices=range(MAX_HOPS + 1),
            default=default,
            help=f"maximum traversal depth (default {default})",
        )
    for sub in (query, pack, check):
        sub.add_argument("--as-of", help="ISO 8601 reference time (default now)")

    command("export", "Export all four tables, including history, as JSON.")
    command("mcp", "Serve read-only MCP requests over stdio.")
    return parser


def _run(store: GraphStore, args: argparse.Namespace) -> dict[str, Any]:
    command = args.command
    if command == "init":
        return {"database": args.db, "journal_mode": store.stats()["journal_mode"]}
    if command == "add-entity":
        attributes = None
        if args.attributes is not None:
            attributes = json.loads(args.attributes)
            if not isinstance(attributes, dict):
                raise ValueError("attributes must be a JSON object")
        return asdict(
            store.add_entity(
                args.key,
                args.name,
                entity_type=args.type,
                attributes=attributes,
                source=args.source,
                agent_id=args.agent_id,
                excerpt=args.excerpt,
                recorded_at=args.recorded_at,
            )
        )
    if command in {"link", "observe"}:
        options = {
            "confidence": args.confidence,
            "valid_from": args.valid_from,
            "valid_to": args.valid_to,
            "recorded_at": args.recorded_at,
            "excerpt": args.excerpt,
            "agent_id": args.agent_id,
            "supersedes": args.supersedes,
        }
        if command == "link":
            return asdict(
                store.link(
                    args.subject,
                    args.relation,
                    args.target,
                    args.source,
                    functional=args.functional,
                    **options,
                )
            )
        return asdict(
            store.observe(
                args.key,
                args.predicate,
                args.value,
                args.source,
                edge_id=args.edge,
                **options,
            )
        )
    if command == "query":
        return store.query(
            args.key,
            search=args.search,
            hops=args.hops,
            direction=args.direction,
            as_of=args.as_of,
            include_history=args.history,
        )
    if command == "pack":
        return build_pack(
            store,
            args.seeds,
            budget=args.budget,
            hops=args.hops,
            direction=args.direction,
            decay=args.decay,
            as_of=args.as_of,
        ).to_dict()
    if command == "audit":
        return dict(
            audit(
                store,
                stale_days=args.stale_days,
                as_of=args.as_of,
                functional_relations=args.functional,
            )
        )
    if command == "export":
        return store.export()
    raise ValueError("unknown command")


def _record(row: dict[str, Any]) -> str:
    if "key" in row:
        body = f"entity:{row['id']}  {row['key']}"
        if row["name"] != row["key"]:
            body += f"  {row['name']}"
        if row["type"]:
            body += f"  ({row['type']})"
        if row["attributes"]:
            body += "  " + json.dumps(row["attributes"], ensure_ascii=False)
        if "hops" in row:
            body += f"  hops={row['hops']}"
    else:
        if "relation" in row:
            body = f"edge:{row['id']}  {row['subject']} -[{row['relation']}]-> {row['target']}"
        else:
            subject = row["entity_key"] or f"edge:{row['edge_id']}"
            body = f"observation:{row['id']}  {subject}  {row['predicate']} = {row['value']}"
        body += f"  confidence={row['confidence']:g}  [{row['valid_from']}, {row['valid_to'] or 'open'})"
        if row["superseded_by"]:
            body += f"  superseded by {row['superseded_by']}"
    return f"{body}  [{row['source']}]"


def _finding(group: str, row: dict[str, Any]) -> str:
    if group == "contradictions":
        values = ", ".join(json.dumps(v, ensure_ascii=False) for v in row["values"])
        return (
            f"{row['entity_key']}  {row['predicate']} = {values}"
            f"  (observations {', '.join(map(str, row['observation_ids']))})"
        )
    if group == "conflicting_edges":
        return (
            f"{row['subject']} -[{row['relation']}]-> {', '.join(row['targets'])}"
            f"  (edges {', '.join(map(str, row['edge_ids']))})"
        )
    if group == "inconsistent_supersessions":
        return f"edge:{row['edge_id']} -> edge:{row['superseded_by']}  {row['reason']}"
    if group == "stale_edges":
        return (
            f"edge:{row['edge_id']}  {row['subject']} -[{row['relation']}]-> {row['target']}"
            f"  last verified {row['last_verified']} ({row['age_days']:.1f} days ago)"
        )
    return f"entity:{row['id']}  {row['key']}"


def _human(command: str, data: dict[str, Any]) -> str:
    if command == "init":
        return f"Ready  {data['database']}  ({data['journal_mode']})"
    if command == "query":
        return (
            "\n".join(
                _record(row)
                for group in ("entities", "edges", "observations")
                for row in data[group]
            )
            or "No results."
        )
    if command == "audit":
        total = data["total"]
        lines = [f"{total} finding" if total == 1 else f"{total} findings"]
        for name, rows in data["details"].items():
            lines.append(f"{name.replace('_', ' ').capitalize()}  {len(rows)}")
            lines.extend(f"  {_finding(name, row)}" for row in rows)
        return "\n".join(lines)
    return _record(data)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "mcp":
            serve(args.db)
            return 0
        with GraphStore(args.db, read_only=args.command not in _WRITES) as store:
            data = _run(store, args)
        if args.json or args.command == "export":
            print(json.dumps(data, ensure_ascii=False))
        elif args.command == "pack":
            sys.stdout.write(data["text"])
            sys.stdout.flush()
            if data["text"] and sys.stdout.isatty():
                print(file=sys.stderr)
            print(
                f"{data['items_included']} included, {data['items_dropped']} dropped, "
                f"{data['estimated_tokens']}/{data['budget']} estimated tokens",
                file=sys.stderr,
            )
        else:
            print(_human(args.command, data))
        return 0
    except (ValueError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

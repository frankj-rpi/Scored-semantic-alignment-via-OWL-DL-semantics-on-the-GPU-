"""Prepare ORE 2015 Functional-Syntax ontologies for TensorKG comparison.

ORE's task pools contain one mixed TBox/RBox/ABox ontology per ``.owl`` file.
``oracle_compare`` deliberately accepts RDF schema and data files separately,
so this tool uses the existing OWLAPI helper to read Functional Syntax and
write a disjoint RDF/XML schema/ABox pair for every selected source ontology.

The resulting manifest is intentionally boring: each record has ``schema``
and ``data`` paths that can be passed directly to ``src.oracle_compare``.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Sequence
from urllib.parse import quote, urlsplit

from .oracle_compare import DEFAULT_OWLAPI_HOME, _compile_owlapi_helper, _resolve_elk_classpath

# RFC 3986 reserved/unreserved characters plus '%' to avoid double-encoding
# already percent-escaped sequences.
_URI_SAFE_CHARS = ":/?#[]@!$&'()*+,;=%"
_ANYURI_DISALLOWED_RE = re.compile(r'[\s<>"{}|\\^`]')
_RDFXML_ANYURI_LITERAL_RE = re.compile(
    r'(<[^>]+\brdf:datatype="(?:http://www\.w3\.org/2001/XMLSchema#|xsd:)anyURI"[^>]*>)([^<]*)(</[^>]+>)',
    re.DOTALL,
)
_MOJIBAKE_ENCODINGS = ("cp1252", "mac_roman", "latin1")


def _repair_uri_mojibake(value: str) -> str:
    """Best-effort repair of UTF-8 text mistakenly decoded as a legacy encoding."""
    if value.isascii():
        return value
    for enc in _MOJIBAKE_ENCODINGS:
        try:
            recovered = value.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if recovered != value:
            return recovered
    return value


def _is_valid_anyuri(value: str) -> bool:
    """Return True if ``value`` is a strict ASCII URI safe for OWLAPI/HermiT."""
    if not value.isascii():
        return False
    if _ANYURI_DISALLOWED_RE.search(value):
        return False
    try:
        urlsplit(value)
    except ValueError:
        return False
    return True


def _normalize_anyuri(raw_value: str) -> tuple[str, bool]:
    """Repair mojibake and UTF-8 percent-encode an ``xsd:anyURI`` literal value.

    Returns ``(normalized_value, changed)``.
    """
    if _is_valid_anyuri(raw_value):
        return raw_value, False
    repaired = _repair_uri_mojibake(raw_value)
    encoded = quote(repaired, safe=_URI_SAFE_CHARS)
    return encoded, encoded != raw_value


def repair_rdfxml_anyuris(path: Path) -> int:
    """Validate and repair ``xsd:anyURI`` literals in an RDF/XML file in place.

    The file is only rewritten if at least one literal changes. Returns the
    number of modified ``xsd:anyURI`` literals.
    """
    text = path.read_text(encoding="utf-8")
    repaired_count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal repaired_count
        open_tag, raw_body, close_tag = match.groups()
        unescaped = html.unescape(raw_body)
        normalized, changed = _normalize_anyuri(unescaped)
        if not changed:
            return match.group(0)
        repaired_count += 1
        return f"{open_tag}{html.escape(normalized, quote=False)}{close_tag}"

    updated = _RDFXML_ANYURI_LITERAL_RE.sub(_replace, text)
    if repaired_count > 0:
        path.write_text(updated, encoding="utf-8")
    return repaired_count


def _selection(
    pool_root: Path,
    *,
    track: str,
    task: str,
    ontology_names: Sequence[str],
    limit: int | None,
) -> list[str]:
    if ontology_names:
        names = list(dict.fromkeys(ontology_names))
    else:
        order_path = pool_root / track / task / "fileorder.txt"
        if not order_path.is_file():
            raise FileNotFoundError(f"ORE task order file does not exist: {order_path}")
        names = [line.strip() for line in order_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        names = names[:limit]
    return names


def prepare_ore2015(
    *,
    pool_root: str = "data/ore2015_sample/pool_sample",
    output_root: str = "data/ore2015_prepared",
    track: str = "dl",
    task: str = "instantiation",
    ontology_names: Sequence[str] = (),
    limit: int | None = None,
    overwrite: bool = False,
    sort_by_size: bool = False,
    validate_uris: bool = False,
    owlapi_home: str | None = None,
) -> list[dict[str, object]]:
    """Convert selected ORE ontologies and return their manifest records."""
    source_root = Path(pool_root)
    files_root = source_root / "files"
    destination_root = Path(output_root) / track / task
    classpath = _resolve_elk_classpath(
        elk_classpath=None,
        elk_jar=None,
        owlapi_home=owlapi_home or str(DEFAULT_OWLAPI_HOME),
    )
    if not classpath:
        raise RuntimeError("Could not resolve an OWLAPI classpath; pass --owlapi-home.")
    helper_dir = _compile_owlapi_helper(classpath=classpath)
    run_classpath = os.pathsep.join((str(helper_dir), classpath))
    names = _selection(
        source_root,
        track=track,
        task=task,
        ontology_names=ontology_names,
        limit=limit,
    )
    records: list[dict[str, object]] = []
    for ordinal, name in enumerate(names, start=1):
        # The ORE file-order lists are filenames, not paths.  Reject a path
        # component rather than letting a manifest select arbitrary files.
        if Path(name).name != name:
            raise ValueError(f"ORE file-order entry is not a bare filename: {name!r}")
        source = files_root / name
        if not source.is_file():
            raise FileNotFoundError(f"ORE ontology listed by {track}/{task} is missing: {source}")
        case_root = destination_root / source.stem
        schema = case_root / "schema.rdf"
        data = case_root / "data.rdf"
        elapsed_seconds = 0.0
        status = "cached"
        helper_output = ""
        repaired_uris = 0
        if overwrite or not (schema.is_file() and data.is_file()):
            case_root.mkdir(parents=True, exist_ok=True)
            command = [
                "java", "-cp", run_classpath, "OwlapiOracleRunner",
                "--split-abox-rdfxml", str(source.resolve()),
                str(schema.resolve()), str(data.resolve()),
            ]
            print(f"[ORE {ordinal}/{len(names)}] converting {name}", file=sys.stderr, flush=True)
            started = perf_counter()
            try:
                completed = subprocess.run(command, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                stderr_msg = (exc.stderr or "").strip()
                stdout_msg = (exc.stdout or "").strip()
                print(
                    f"[ORE {ordinal}/{len(names)}] ERROR converting {name} (exit={exc.returncode})",
                    file=sys.stderr,
                    flush=True,
                )
                if stderr_msg:
                    print(stderr_msg, file=sys.stderr, flush=True)
                if stdout_msg:
                    print(stdout_msg, file=sys.stderr, flush=True)
                continue
            elapsed_seconds = perf_counter() - started
            helper_output = completed.stdout.strip()
            status = "converted"
            if validate_uris:
                repaired_uris = repair_rdfxml_anyuris(schema) + repair_rdfxml_anyuris(data)
        elif validate_uris:
            started = perf_counter()
            repaired_uris = repair_rdfxml_anyuris(schema) + repair_rdfxml_anyuris(data)
            elapsed_seconds = perf_counter() - started
            if repaired_uris > 0:
                status = "repaired"
                print(
                    f"[ORE {ordinal}/{len(names)}] repaired {repaired_uris} xsd:anyURI literal(s) in {name}",
                    file=sys.stderr,
                    flush=True,
                )
        records.append({
            "source": str(source),
            "schema": str(schema),
            "data": str(data),
            "track": track,
            "task": task,
            "status": status,
            "repaired_uris": repaired_uris,
            "elapsed_seconds": round(elapsed_seconds, 6),
            "helper_output": helper_output,
        })
    if sort_by_size:
        records.sort(key=lambda record: (
            Path(str(record["schema"])).stat().st_size
            + Path(str(record["data"])).stat().st_size
        ))
    destination_root.mkdir(parents=True, exist_ok=True)
    manifest_path = destination_root / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"prepared": len(records), "manifest": str(manifest_path)}, indent=2))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ORE 2015 Functional Syntax inputs into schema/ABox RDF/XML pairs.")
    parser.add_argument("--pool-root", default="data/ore2015_sample/pool_sample")
    parser.add_argument("--output-root", default="data/ore2015_prepared")
    parser.add_argument("--track", choices=("dl", "el"), default="dl")
    parser.add_argument("--task", choices=("instantiation", "classification", "consistency"), default="instantiation")
    parser.add_argument("--ontology", action="append", dest="ontology_names", default=[], help="ORE filename from the task fileorder (repeatable).")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-uris", action="store_true", help="Validate, repair mojibake, and percent-encode xsd:anyURI literals in schema.rdf and data.rdf.")
    parser.add_argument("--owlapi-home", default=str(DEFAULT_OWLAPI_HOME))
    parser.add_argument(
        "--sort-by-size",
        action="store_true",
        help="Sort manifest by combined schema and data file size, smallest first."
    )
    args = parser.parse_args()
    prepare_ore2015(
        pool_root=args.pool_root,
        output_root=args.output_root,
        track=args.track,
        task=args.task,
        ontology_names=args.ontology_names,
        limit=args.limit,
        overwrite=args.overwrite,
        validate_uris=args.validate_uris,
        owlapi_home=args.owlapi_home,
        sort_by_size=args.sort_by_size,
    )


if __name__ == "__main__":
    main()

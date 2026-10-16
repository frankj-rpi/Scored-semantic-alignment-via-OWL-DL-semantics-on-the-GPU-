"""Reproducible pass-level timing for native ABox preprocessing.

This is intentionally a lowering benchmark, not an engine/oracle benchmark:
each profile enables one preprocessing family and reports both end-to-end
dataset construction and the pass timings collected by ``PreprocessingTimings``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

from .ontology_parse import load_reasoning_dataset


_BASE_OPTIONS = {
    "materialize_hierarchy": False,
    "materialize_atomic_domain_range": False,
    "materialize_horn_safe_domain_range": False,
    "materialize_sameas": False,
    "materialize_haskey_equality": False,
    "materialize_reflexive_properties": False,
    "materialize_target_roles": False,
}

_PROFILES = {
    "base": {},
    "hierarchy": {"materialize_hierarchy": True},
    "atomic_domain_range": {"materialize_atomic_domain_range": True},
    "horn_domain_range": {"materialize_horn_safe_domain_range": True},
    "sameas": {"materialize_sameas": True},
    "reflexive": {"materialize_reflexive_properties": True},
    "target_roles": {"materialize_target_roles": True},
}

_TIMING_FIELDS = (
    "native_abox_alignment_elapsed_ms",
    "native_abox_hierarchy_elapsed_ms",
    "native_abox_domain_range_elapsed_ms",
    "native_abox_reflexive_elapsed_ms",
    "native_abox_target_role_elapsed_ms",
    "hierarchy_elapsed_ms",
    "atomic_domain_range_elapsed_ms",
    "horn_safe_domain_range_elapsed_ms",
    "sameas_elapsed_ms",
    "reflexive_elapsed_ms",
    "target_role_elapsed_ms",
    "kgraph_build_elapsed_ms",
)


def _process_memory_mib() -> tuple[float | None, float | None]:
    """Return current RSS and process high-water mark when the OS exposes it."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        if ok:
            scale = 1024 * 1024
            return counters.WorkingSetSize / scale, counters.PeakWorkingSetSize / scale
    return None, None


def _one_run(
    *, schema: list[str], data: list[str], loader: str, profile: str,
    target_class: str, trace_python_memory: bool,
) -> dict[str, Any]:
    options = {**_BASE_OPTIONS, **_PROFILES[profile]}
    if profile == "target_roles":
        options["target_classes"] = [target_class]
    rss_before_mib, peak_before_mib = _process_memory_mib()
    if trace_python_memory:
        tracemalloc.start()
    started = time.perf_counter()
    dataset = load_reasoning_dataset(
        schema_paths=schema,
        data_paths=data,
        data_loader=loader,
        **options,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    peak_bytes: int | None = None
    if trace_python_memory:
        _current, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    rss_after_mib, peak_after_mib = _process_memory_mib()
    timings = dataset.preprocessing_timings
    return {
        "loader": loader,
        "profile": profile,
        "wall_ms": wall_ms,
        # This is Python-managed allocation only.  fastkg/Raptor2 allocation
        # must be measured externally (for example with a process RSS tool).
        "python_traced_peak_mib": (
            peak_bytes / (1024 * 1024) if peak_bytes is not None else None
        ),
        "process_rss_before_mib": rss_before_mib,
        "process_rss_after_mib": rss_after_mib,
        "process_peak_rss_mib": peak_after_mib or peak_before_mib,
        "used_native_abox_lowering": timings.used_native_abox_lowering,
        "fallback_reasons": list(timings.native_abox_fallback_reasons),
        **{field: getattr(timings, field) for field in _TIMING_FIELDS},
    }


def _median_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    first = records[0]
    summary = {
        key: value
        for key, value in first.items()
        if not isinstance(value, float)
    }
    for key, value in first.items():
        if isinstance(value, float):
            summary[key] = statistics.median(record[key] for record in records)
    wall_values = [record["wall_ms"] for record in records]
    summary["wall_ms_min"] = min(wall_values)
    summary["wall_ms_max"] = max(wall_values)
    summary["wall_ms_stdev"] = statistics.stdev(wall_values) if len(wall_values) > 1 else 0.0
    summary["runs"] = len(records)
    summary["native_fallback_rate"] = sum(not record["used_native_abox_lowering"] for record in records) / len(records)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark isolated native/RDFLib preprocessing profiles.")
    parser.add_argument("--schema", nargs="+", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--loaders", nargs="+", choices=("rdflib", "fastkg"), default=("rdflib", "fastkg"))
    parser.add_argument("--profiles", nargs="+", choices=tuple(_PROFILES), default=tuple(_PROFILES))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--trace-python-memory", action="store_true",
        help="Report Python-managed peak allocation; this materially perturbs timing.",
    )
    parser.add_argument("--target-class", default="http://benchmark/OWL2Bench#Student")
    parser.add_argument("--json-path", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    records: list[dict[str, Any]] = []
    for loader in args.loaders:
        for profile in args.profiles:
            trials = [
                _one_run(
                    schema=args.schema,
                    data=args.data,
                    loader=loader,
                    profile=profile,
                    target_class=args.target_class,
                    trace_python_memory=args.trace_python_memory,
                )
                for _ in range(args.runs)
            ]
            summary = _median_record(trials)
            records.append(summary)
            print(json.dumps(summary, sort_keys=True))
    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

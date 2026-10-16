"""Explicit boundary for the eventual fastkg-only runtime.

This module intentionally has no RDFLib imports.  It lets public entry points
state whether RDFLib compatibility is allowed while Phase D removes the last
compatibility graph operations.
"""
from __future__ import annotations


class NativeRuntimeFeatureError(RuntimeError):
    """A requested operation is not available in the fastkg-only runtime."""


_RDF_COMPATIBILITY_POLICIES = frozenset({"auto", "required", "forbid"})


def normalize_rdf_compatibility(policy: str) -> str:
    normalized = policy.strip().lower()
    if normalized not in _RDF_COMPATIBILITY_POLICIES:
        choices = ", ".join(sorted(_RDF_COMPATIBILITY_POLICIES))
        raise ValueError(f"rdf_compatibility must be one of: {choices}.")
    return normalized


def require_rdf_compatibility(policy: str, *, operation: str) -> str:
    """Validate the compatibility policy for a currently RDFLib-backed step."""
    normalized = normalize_rdf_compatibility(policy)
    if normalized == "forbid":
        raise NativeRuntimeFeatureError(
            f"{operation} is not available in the fastkg-only runtime yet: "
            "it still requires the RDFLib compatibility graph layer. "
            "Install requirements-validation.txt (or use rdf_compatibility='auto') "
            "until the native-only implementation lands."
        )
    return normalized

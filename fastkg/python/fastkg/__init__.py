import os
from pathlib import Path

_dll_directory = None

if os.name == "nt":
    _dll_directory = os.add_dll_directory(str(Path(__file__).resolve().parent))

from ._fastkg import load_file, load_files, load_rdfxml

__all__ = ["load_file", "load_files", "load_rdfxml"]

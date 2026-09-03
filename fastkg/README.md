# fastkg

`fastkg` is an optional Raptor2/pybind11 reader that produces NumPy CSR arrays.
Install it from this directory with `pip install .`; its wheel includes the
Windows Raptor2 runtime DLLs beside the extension module.

The binding returns RDF terms in N-Triples-compatible form.  Convert a loaded
ABox into TensorKG with:

```python
from fastkg import load_file
from src.fastkg_bridge import fastkg_payload_to_native_abox

native_abox = fastkg_payload_to_native_abox(load_file("data.rdf", "rdfxml"))
```

At TensorKG's file-loading boundary, `data_loader="auto"` is the default: it
uses fastkg when installed and otherwise falls back to rdflib.  Select
`data_loader="fastkg"` to require it, or `data_loader="rdflib"` to opt out.

TensorKG canonicalizes plain literals and explicit `^^xsd:string` values to
the same RDF 1.1-style `xsd:string` term identity across both loader paths.

Use Raptor parser names such as `rdfxml`, `turtle`, or `ntriples`; `guess` is
the default.  The current TensorKG compiler/preprocessor still needs rdflib for
the OWL TBox and for graph-transforming preprocessing passes.  This bridge is
therefore the native ABox boundary, not yet an rdflib-free end-to-end loader.

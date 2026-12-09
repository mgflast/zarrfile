"""File-kind detection and write-format resolution.

The whole point of zarrfile is that reads should transparently handle both real
``.mrc`` files and Zarr stores. We decide what a file *is* from its name and, if the
name is ambiguous, from its first bytes. Writes pick a format from an explicit flag, else
from the name: only a name ending in ``.zarr`` becomes a Zarr store; every other name is
written as MRC, unchanged, exactly as mrcfile would.
"""

import os

# Extensions that mean "this is a conventional MRC-family file".
MRC_EXTENSIONS = frozenset({
    ".mrc", ".mrcs", ".map", ".rec", ".st", ".ali", ".preali",
})
# Extensions that mean "this is a zarrfile store".
ZARR_EXTENSIONS = frozenset({".zarr"})

# A zarrfile store is a single-file Zarr ZipStore -> it starts with the ZIP magic.
_ZIP_MAGIC = b"PK\x03\x04"

MRC = "mrc"
ZARR = "zarr"


def _strip_sep(name):
    """'a.zarr/' -> 'a.zarr' (shell tab-completion adds the slash to a directory store)."""
    name = str(name)
    stripped = name.rstrip("/\\")
    return stripped if stripped else name


def _split_known_ext(name):
    """Return the recognised extension (lowercased) for ``name``, or ``''``.

    Handles the double extension ``.zarr.zip`` as ``.zarr``.
    """
    lower = _strip_sep(name).lower()
    if lower.endswith(".zarr.zip"):
        return ".zarr"
    _, ext = os.path.splitext(lower)
    return ext


def kind_from_name(name):
    """Return ``MRC`` or ``ZARR`` from the filename alone, or ``None`` if unknown."""
    ext = _split_known_ext(name)
    if ext in ZARR_EXTENSIONS:
        return ZARR
    if ext in MRC_EXTENSIONS:
        return MRC
    return None


def detect_kind_for_read(name):
    """Decide how to read ``name``: ``MRC`` or ``ZARR``.

    Extension wins; if the extension is unrecognised we sniff the first bytes for the
    ZIP magic that every zarrfile store begins with, and otherwise assume MRC.
    """
    named = kind_from_name(name)
    if named is not None:
        return named
    if os.path.isdir(name):   # a directory can only be a (directory) zarr store, never an MRC file
        return ZARR
    try:
        with open(name, "rb") as handle:
            head = handle.read(4)
        if head == _ZIP_MAGIC:
            return ZARR
    except OSError:
        pass
    return MRC


def resolve_write(name, fmt):
    """Resolve the on-disk format and normalise the output path.

    Args:
        name: The path the caller asked to write.
        fmt: ``'zarr'``, ``'mrc'`` or ``None`` (infer). ``None`` means: a name ending in
            ``.zarr`` is a Zarr store, and anything else is written as MRC under exactly the
            name given - as mrcfile would (``x.mrc.gz``, ``x.tmp``, no extension).

    Returns:
        ``(kind, path)`` where ``kind`` is :data:`MRC`/:data:`ZARR`. The path is only changed
        when an explicit ``fmt`` contradicts its extension (``fmt='zarr'`` for ``x.mrc``
        writes ``x.zarr``), so that a reader can tell from the name what the file holds.
    """
    name = _strip_sep(name)
    if fmt is None:
        return (ZARR if kind_from_name(name) == ZARR else MRC), name
    fmt = str(fmt).lower()
    if fmt not in (MRC, ZARR):
        raise ValueError("format must be 'zarr', 'mrc' or None, not {!r}".format(fmt))
    return fmt, _normalise_ext(name, fmt)


def _normalise_ext(name, kind):
    """Give ``name`` an extension that matches ``kind`` (leave it alone if it already does)."""
    ext = _split_known_ext(name)
    if kind == ZARR:
        if ext == ".zarr":
            return name
        base = name[: -len(ext)] if ext else name
        return base + ".zarr"
    # kind == MRC
    if ext in MRC_EXTENSIONS:
        return name
    base = name[: -len(ext)] if ext else name
    return base + ".mrc"

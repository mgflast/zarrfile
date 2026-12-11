"""zarrfile -- a drop-in, compressed replacement for :mod:`mrcfile`.

Import it in place of mrcfile::

    import zarrfile as mrcfile

and every ``open``/``new``/``mmap``/``read`` call keeps working. Real ``.mrc`` files are
handed straight to the installed :mod:`mrcfile` (bit-identical behaviour), while ``.zarr``
paths use a compressed Zarr backend that stores the full MRC header -- so pixel size and volume
dimensions round-trip losslessly. New stores are single zip files by default; set the environment
variable ``ZARRFILE_STORE=dir`` (or pass ``store='dir'``) for directory stores.

Reads auto-detect the format from the file; writes default to Zarr but honour an explicit
``format=`` flag or a recognised extension (``.mrc`` stays real MRC).
"""

__version__ = "0.3.0"

import mrcfile as _mrcfile

from ._dispatch import detect_kind_for_read, resolve_write, ZARR, MRC
from ._zarr import ZarrObject, default_store

__all__ = [
    "open", "mmap", "new", "read", "write", "validate", "new_mmap", "open_async",
    "ZarrObject", "default_store", "__version__",
]


def open(name, mode="r", permissive=False, header_only=False):
    """Open an MRC or Zarr file. Mirrors :func:`mrcfile.open`."""
    if detect_kind_for_read(name) == ZARR:
        if mode not in ("r",):
            raise NotImplementedError(
                "zarrfile only supports mode='r' for reading .zarr stores (got {!r}); "
                "use new() to (re)write.".format(mode)
            )
        return ZarrObject(name, mode="r", header_only=header_only)
    return _mrcfile.open(name, mode=mode, permissive=permissive, header_only=header_only)


def mmap(name, mode="r", permissive=False):
    """Open a file with lazy, chunk-on-demand data access. Mirrors :func:`mrcfile.mmap`.

    For ``.zarr`` stores ``.data`` is a lazy Zarr array: slicing reads and decompresses
    only the chunks it touches (lossless stores only; lossy stores are materialised).
    """
    if detect_kind_for_read(name) == ZARR:
        if mode not in ("r",):
            raise NotImplementedError(
                "zarrfile only supports mode='r' for mmap of .zarr stores (got {!r})".format(mode)
            )
        return ZarrObject(name, mode="r", lazy=True)
    return _mrcfile.mmap(name, mode=mode, permissive=permissive)


def new(name, data=None, overwrite=False, format=None, compression=None,
        lossy=None, chunks=None, clevel=5, compressor=None, store=None):
    """Create a new file for writing. Mirrors :func:`mrcfile.new`, plus storage controls.

    Args:
        name: Output path. Its extension is normalised to match the chosen format.
        data: Optional array to store immediately (equivalent to calling ``set_data``).
        overwrite: Overwrite an existing file instead of raising.
        format: ``'zarr'``, ``'mrc'`` or ``None``. ``None`` infers from the extension and
            otherwise defaults to ``'zarr'``.
        compression: Passed through to :func:`mrcfile.new` for the ``mrc`` path only.
        lossy: ``None`` (lossless, default), ``'uint8'`` or ``'float16'`` -- Zarr path only.
        chunks: Explicit Zarr chunk shape (defaults to cubic 128-voxel chunks).
        clevel: Blosc/zstd compression level (Zarr path only).
        compressor: A custom numcodecs codec to use instead of the default (Zarr path only).
        store: Zarr layout -- ``'zip'`` writes a single file; ``'dir'`` writes an OME-Zarr
            directory store (one file per chunk) that opens directly in ChimeraX / ImageJ /
            napari. ``None`` (default): :func:`default_store`, i.e. ``'zip'`` unless the
            environment variable ZARRFILE_STORE is ``dir``.
    """
    kind, path = resolve_write(name, format)
    if kind == MRC:
        obj = _mrcfile.new(path, data=data, compression=compression, overwrite=overwrite)
        return obj
    obj = ZarrObject(path, mode="w", overwrite=overwrite, lossy=lossy,
                     chunks=chunks, clevel=clevel, compressor=compressor, store=store)
    if data is not None:
        obj.set_data(data)
    return obj


def read(name):
    """Read a file and return its data as a bare :class:`numpy.ndarray`. Mirrors :func:`mrcfile.read`."""
    if detect_kind_for_read(name) == ZARR:
        obj = ZarrObject(name, mode="r")
        try:
            return obj.data
        finally:
            obj.close()
    return _mrcfile.read(name)


def write(name, data=None, overwrite=False, voxel_size=None, format=None, **kwargs):
    """Convenience one-shot writer. Mirrors :func:`mrcfile.write` with a ``format`` flag."""
    kind, path = resolve_write(name, format)
    if kind == MRC:
        return _mrcfile.write(path, data=data, overwrite=overwrite, voxel_size=voxel_size)
    with new(path, data=data, overwrite=overwrite, format="zarr", **kwargs) as obj:
        if voxel_size is not None:
            obj.voxel_size = voxel_size


def validate(name, print_file=None):
    """Validate a file. Delegates to :func:`mrcfile.validate` for MRC; basic checks for Zarr."""
    if detect_kind_for_read(name) != ZARR:
        return _mrcfile.validate(name, print_file=print_file)
    try:
        with ZarrObject(name, mode="r") as obj:
            hdr = obj.header
            shape = obj.data.shape
            expected = (int(hdr.nz), int(hdr.ny), int(hdr.nx))
            ok = (tuple(shape) == expected) or (len(shape) == 2 and shape == expected[1:])
        return bool(ok)
    except Exception as exc:  # noqa: BLE001 - validation reports failure, never raises
        if print_file is not None:
            print("zarrfile validation failed for {}: {}".format(name, exc), file=print_file)
        return False


def new_mmap(name, shape, mrc_mode=0, fill=None, overwrite=False,
             extended_header=None, exttyp=None, format=None):
    """Create a new file sized for ``shape`` without holding all data in memory.

    The Zarr path does not memory-map on write (ZipStore is write-once); it allocates the
    array in memory and writes on close. For the MRC path this delegates to
    :func:`mrcfile.new_mmap` unchanged.
    """
    kind, path = resolve_write(name, format)
    if kind == MRC:
        return _mrcfile.new_mmap(path, shape, mrc_mode=mrc_mode, fill=fill,
                                 overwrite=overwrite, extended_header=extended_header,
                                 exttyp=exttyp)
    import numpy as np
    from mrcfile.utils import dtype_from_mode
    dtype = dtype_from_mode(mrc_mode)
    arr = np.full(shape, fill, dtype=dtype) if fill is not None else np.zeros(shape, dtype=dtype)
    obj = ZarrObject(path, mode="w", overwrite=overwrite)
    obj.set_data(arr)
    return obj


def open_async(name, mode="r", permissive=False):
    """Open a file asynchronously. Delegates to mrcfile for MRC; synchronous for Zarr.

    For ``.zarr`` stores this returns a tiny wrapper exposing ``.result()`` (matching the
    mrcfile async API surface) that opens the store on demand.
    """
    if detect_kind_for_read(name) != ZARR:
        return _mrcfile.open_async(name, mode=mode, permissive=permissive)

    class _SyncFuture(object):
        def result(self):
            return open(name, mode=mode, permissive=permissive)

    return _SyncFuture()

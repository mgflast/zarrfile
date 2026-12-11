"""The Zarr-backed MRC object (OME-NGFF layout).

:class:`ZarrObject` subclasses :class:`mrcfile.mrcobject.MrcObject`, so everything that
makes an MRC object behave like one -- ``set_data``, the ``voxel_size`` getter/setter,
header synthesis, dimension/stat updates -- is inherited *unchanged* from mrcfile and is
therefore byte-for-byte identical. This class only adds the storage layer.

The store is written as **OME-Zarr / OME-NGFF v0.4**. By default it is a single zip file (one
file per volume, which keeps file-count quotas on cluster file systems in check). With
``store='dir'``, or ``ZARRFILE_STORE=dir`` in the environment, it is a directory store that opens
directly in ChimeraX (chimerax-ome-zarr), ImageJ/Fiji and napari:

    <name>.zarr/                 # directory store (the zip holds the same entries)
        .zattrs                  # { "multiscales": [...], "mrc_header": <b64>, ... }
        .zgroup
        0/                       # the full-resolution array (single level; no pyramid)

The voxel size is written both as the NGFF ``scale`` coordinate transform (so viewers show
the correct physical dimensions) and inside the full 1024-byte MRC header, which is
serialised into the group attrs so pixel size and volume dimensions round-trip losslessly.
"""

import base64
import os
import shutil

import numpy as np
import zarr
from numcodecs import Blosc

from mrcfile.mrcobject import MrcObject
from mrcfile.dtypes import HEADER_DTYPE
from mrcfile import utils as _mrcutils

from . import __version__ as _version

# The full-resolution array lives at "0" (OME-NGFF). "data" is read as a fallback so
# stores written by earlier zarrfile versions still open.
_DATA_KEY = "0"
_LEGACY_DATA_KEY = "data"
_HEADER_ATTR = "mrc_header"
_LOSSY_ATTR = "lossy"
_QUANT_ATTR = "quant"
_VERSION_ATTR = "zarrfile_version"
_MULTISCALES_ATTR = "multiscales"
_NGFF_VERSION = "0.4"
_SPACE_UNIT = "angstrom"

_MAX_CHUNK = 128  # cubic chunk edge; a directory store has one file per chunk
_STORE_ENV = "ZARRFILE_STORE"
_STORE_TYPES = ("zip", "dir")
_ZIP_MAGIC = b"PK\x03\x04"


def default_store():
    """The store type new .zarr volumes get when ``store`` is not given: ``'zip'`` (one file),
    or ``'dir'`` when the environment variable ZARRFILE_STORE is set to ``dir``."""
    value = os.environ.get(_STORE_ENV, "zip").strip().lower() or "zip"
    if value not in _STORE_TYPES:
        raise ValueError("{}={!r}: use 'zip' or 'dir'".format(_STORE_ENV, value))
    return value


def _default_chunks(shape):
    """Cubic chunks of at most :data:`_MAX_CHUNK` per axis (``None`` for empty arrays)."""
    if any(dim == 0 for dim in shape):
        return None
    return tuple(min(dim, _MAX_CHUNK) for dim in shape)


_ZARR_DIR_MARKERS = (".zgroup", ".zarray", ".zattrs", "zarr.json")


class _NewZipStore(zarr.ZipStore):
    """A zip store written from scratch. zarr deletes the chunks it does not write because they
    are all zero; a zip cannot delete, but a new one never holds them, so they are reported absent."""

    def __delitem__(self, key):
        if key in self:
            raise NotImplementedError("a zip store cannot delete {!r}".format(key))
        raise KeyError(key)


def _check_replaceable(path):
    """Raise unless whatever is at ``path`` may be deleted to write a new store there: a zarr
    store (directory or zip), an empty directory, or an empty file. Anything else - in particular
    a directory of other data - is never deleted, whatever ``overwrite`` says."""
    if not os.path.lexists(path):
        return
    if os.path.islink(path):
        raise ValueError("Refusing to overwrite {!r}: it is a symbolic link".format(path))
    if os.path.isdir(path):
        entries = os.listdir(path)
        if not entries or any(m in entries for m in _ZARR_DIR_MARKERS):
            return
        raise ValueError("Refusing to overwrite {!r}: it is a directory that is not a zarr store".format(path))
    if os.path.getsize(path) == 0 or _is_zip_store(path):
        return
    raise ValueError("Refusing to overwrite {!r}: it is a file that is not a zarr store".format(path))


def _clear_directory(path):
    """Empty a directory store but keep the directory. The attributes file goes first, so a
    reader sees the store as unfinished from the first deletion on."""
    for marker in (".zattrs", "zarr.json"):
        try:
            os.remove(os.path.join(path, marker))
        except FileNotFoundError:
            pass
    for entry in os.listdir(path):
        full = os.path.join(path, entry)
        if os.path.isdir(full) and not os.path.islink(full):
            shutil.rmtree(full)
        else:
            os.remove(full)


def _is_zip_store(path):
    """True if ``path`` is an existing single-file (ZipStore) zarr rather than a directory."""
    if os.path.isdir(path):
        return False
    try:
        with open(path, "rb") as handle:
            return handle.read(4) == _ZIP_MAGIC
    except OSError:
        return False


class ZarrObject(MrcObject):
    """An MRC-compatible object stored as a compressed OME-Zarr store.

    Construct via the module-level :func:`zarrfile.open`, :func:`zarrfile.new` and
    :func:`zarrfile.mmap`, not directly.
    """

    def __init__(self, name, mode="r", overwrite=False, header_only=False,
                 lazy=False, lossy=None, chunks=None, clevel=5, compressor=None,
                 store=None):
        super(ZarrObject, self).__init__()
        self._path = name
        self._mode = mode
        self._store = None          # kept open only for lazy reads of a ZipStore
        self._closed = False
        self._needs_write = False

        # Write-time configuration (ignored for reads).
        self._lossy = lossy
        self._chunks = chunks
        self._clevel = clevel
        self._compressor = compressor
        self._store_type = store    # 'zip' (single file) or 'dir' (viewer-openable); None: default_store()

        if mode == "w":
            if store is None:
                self._store_type = default_store()
            elif store not in _STORE_TYPES:
                raise ValueError("store must be 'zip' or 'dir', not {!r}".format(store))
            if not overwrite and os.path.exists(name):
                raise ValueError(
                    "File {!r} already exists; pass overwrite=True to replace it".format(name)
                )
            _check_replaceable(name)   # fail before any work, not only when the data is written
            self._create_default_attributes()
            self._read_only = False
            self._needs_write = True
        elif mode == "r":
            self._load(header_only=header_only, lazy=lazy)
        else:
            raise ValueError("mode must be 'r' or 'w', not {!r}".format(mode))

    # -- writing --------------------------------------------------------------

    def set_data(self, data):
        super(ZarrObject, self).set_data(data)
        self._needs_write = True

    def _set_voxel_size(self, x_size, y_size, z_size):
        super(ZarrObject, self)._set_voxel_size(x_size, y_size, z_size)
        self._needs_write = True

    def _blosc(self):
        if self._compressor is not None:
            return self._compressor
        return Blosc(cname="zstd", clevel=self._clevel, shuffle=Blosc.BITSHUFFLE)

    def _encode(self, data):
        """Return ``(array_to_store, attrs)`` for the current data + header.

        Applies lossy quantisation when requested; the header (which still describes the
        original float data) is always serialised in full.
        """
        attrs = {
            _VERSION_ATTR: _version,
            _HEADER_ATTR: base64.b64encode(self._header.tobytes()).decode("ascii"),
            _LOSSY_ATTR: self._lossy,
        }
        if self._lossy == "uint8":
            d = np.ascontiguousarray(data, dtype=np.float32)
            offset = float(d.min()) if d.size else 0.0
            span = (float(d.max()) - offset) if d.size else 0.0
            scale = span if span > 0 else 1.0
            q = np.clip(np.round((d - offset) / scale * 255.0), 0, 255).astype(np.uint8)
            attrs[_QUANT_ATTR] = {"scale": scale, "offset": offset, "dtype": str(data.dtype)}
            return q, attrs
        if self._lossy == "float16":
            attrs[_QUANT_ATTR] = {"dtype": str(data.dtype)}
            return np.ascontiguousarray(data, dtype=np.float16), attrs
        if self._lossy is not None:
            raise ValueError("lossy must be None, 'uint8' or 'float16', not {!r}".format(self._lossy))
        return np.ascontiguousarray(data), attrs

    def _ngff_multiscales(self, shape):
        """OME-NGFF v0.4 multiscales metadata: one resolution level, voxel size as scale."""
        hdr = self._header
        vx = float(hdr.cella.x) / float(hdr.mx) if hdr.mx else 1.0
        vy = float(hdr.cella.y) / float(hdr.my) if hdr.my else 1.0
        vz = float(hdr.cella.z) / float(hdr.mz) if hdr.mz else 1.0

        if len(shape) == 2:
            axes = [{"name": "y", "type": "space", "unit": _SPACE_UNIT},
                    {"name": "x", "type": "space", "unit": _SPACE_UNIT}]
            scale = [vy, vx]
        elif len(shape) == 3:
            axes = [{"name": "z", "type": "space", "unit": _SPACE_UNIT},
                    {"name": "y", "type": "space", "unit": _SPACE_UNIT},
                    {"name": "x", "type": "space", "unit": _SPACE_UNIT}]
            scale = [vz, vy, vx]
        else:
            # 4D+ (e.g. volume stack): label extra leading axes generically, keep xyz scale.
            axes = [{"name": "t" if i == 0 else "dim{}".format(i), "type": "space"}
                    for i in range(len(shape) - 3)]
            axes += [{"name": "z", "type": "space", "unit": _SPACE_UNIT},
                     {"name": "y", "type": "space", "unit": _SPACE_UNIT},
                     {"name": "x", "type": "space", "unit": _SPACE_UNIT}]
            scale = [1.0] * (len(shape) - 3) + [vz, vy, vx]

        scale = [s if s and s > 0 else 1.0 for s in scale]
        return [{
            "version": _NGFF_VERSION,
            "name": os.path.splitext(os.path.basename(self._path))[0],
            "axes": axes,
            "datasets": [{
                "path": _DATA_KEY,
                "coordinateTransformations": [{"type": "scale", "scale": scale}],
            }],
        }]

    def _open_write_store(self):
        """Open the store for writing, clearing any existing target.

        A directory store is rewritten in place: its contents are removed (the attributes file
        first, which marks the store as unfinished) but the directory itself is kept, so the path
        never stops existing - like an .mrc rewritten in place. Software that claims an output by
        creating it exclusively (os.mkdir) therefore keeps its claim while the store is rewritten.
        A zip store is written to a temporary file and renamed over the target when complete
        (a directory store at the target is removed just before).
        """
        path = self._path
        _check_replaceable(path)   # again: something else may have appeared there since new()
        if self._store_type == "zip":
            self._zip_target = path
            return _NewZipStore("{}.tmp-{}".format(path, os.getpid()), mode="w")
        # directory (OME-Zarr)
        if os.path.isdir(path):
            _clear_directory(path)
        else:
            if os.path.exists(path):
                os.remove(path)   # an empty file (see _check_replaceable)
            os.makedirs(path, exist_ok=True)
        return zarr.DirectoryStore(path)

    def _serialize(self):
        data = self._data if self._data is not None else np.empty(0, dtype=np.int8)
        store_arr, attrs = self._encode(data)
        attrs[_MULTISCALES_ATTR] = self._ngff_multiscales(store_arr.shape)
        chunks = self._chunks if self._chunks is not None else _default_chunks(store_arr.shape)

        self._zip_target = None
        store = self._open_write_store()
        try:
            root = zarr.group(store=store)
            root.array(_DATA_KEY, store_arr, chunks=chunks, compressor=self._blosc(),
                       dimension_separator="/", write_empty_chunks=False)   # all-zero chunks read back as 0
            # The attributes (header, voxel size) are written LAST: a store without them is
            # unfinished, and open() refuses it - as a truncated .mrc fails to open.
            root.attrs.update(attrs)
        finally:
            if hasattr(store, "close"):
                store.close()
        if self._zip_target is not None:
            if os.path.isdir(self._zip_target) and not os.path.islink(self._zip_target):
                _check_replaceable(self._zip_target)
                shutil.rmtree(self._zip_target)        # a directory store being replaced by a zip
            os.replace(store.path, self._zip_target)   # complete file, renamed into place
        self._needs_write = False

    def flush(self):
        """Write the current data + header to disk (no-op for read mode)."""
        if self._mode == "w" and self._needs_write:
            self._serialize()

    # -- reading --------------------------------------------------------------

    def _open_read_store(self):
        if _is_zip_store(self._path):
            return zarr.ZipStore(self._path, mode="r"), True
        return zarr.DirectoryStore(self._path), False

    def _load(self, header_only, lazy):
        if not os.path.exists(self._path):
            raise FileNotFoundError("No such file or zarr store: {!r}".format(self._path))
        if os.path.isdir(self._path) and not os.path.exists(os.path.join(self._path, ".zattrs")):
            # No attributes file: an empty claim directory, or a store that is still being written
            # (or whose write was interrupted). Its chunks would read as zeros, so refuse it, as
            # mrcfile refuses a truncated .mrc.
            raise ValueError("{!r} is not a complete zarr store (it is empty, still being written, "
                             "or its write was interrupted)".format(self._path))
        store, is_zip = self._open_read_store()
        keep_store_open = False
        try:
            root = zarr.open_group(store=store, mode="r")
            attrs = dict(root.attrs)
            key = _DATA_KEY if _DATA_KEY in root else _LEGACY_DATA_KEY
            z = root[key]
            self._header = _header_from_attrs(attrs, z.shape, z.dtype)
            self._extended_header = np.empty(0, dtype="V1")

            if header_only:
                self._data = None
            else:
                lossy = attrs.get(_LOSSY_ATTR)
                if lossy:
                    # Quantised data must be materialised to be dequantised back to float.
                    self._data = _dequantize(z[:], attrs)
                elif lazy:
                    self._data = z          # lazy zarr.Array; slicing reads only needed chunks
                    keep_store_open = is_zip
                else:
                    self._data = z[:]
        finally:
            if keep_store_open:
                self._store = store
            elif hasattr(store, "close"):
                store.close()
        self._read_only = True

    # -- lifecycle ------------------------------------------------------------

    def close(self):
        if self._closed:
            return
        try:
            if self._mode == "w" and self._needs_write:
                self._serialize()
        finally:
            # Closed even if the write failed or was interrupted: otherwise __del__ would write the
            # store again later, after the caller may have removed it.
            self._needs_write = False
            if self._store is not None:
                self._store.close()
                self._store = None
            self._data = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _header_from_attrs(attrs, shape, dtype):
    """Rebuild the MRC header. Prefer the serialised header; else synthesise from NGFF."""
    blob = attrs.get(_HEADER_ATTR)
    if blob is not None:
        raw = base64.b64decode(blob)
        # frombuffer is read-only; copy so callers can inspect freely. Reshape to a 0-d record,
        # as mrcfile's header is: a (1,) array would make header.nx and voxel_size 1-element arrays.
        return np.frombuffer(raw, dtype=HEADER_DTYPE).copy().reshape(()).view(np.recarray)
    return _synthesize_header(shape, dtype, _voxel_from_multiscales(attrs, len(shape)))


def _voxel_from_multiscales(attrs, ndim):
    """Extract (x, y, z) voxel size from an OME-NGFF multiscales block, if present."""
    try:
        ms = attrs[_MULTISCALES_ATTR][0]
        scale = ms["datasets"][0]["coordinateTransformations"][0]["scale"]
        scale = list(scale)[-3:] if ndim >= 3 else list(scale)[-2:]
    except (KeyError, IndexError, TypeError):
        return (1.0, 1.0, 1.0)
    if len(scale) == 2:
        vy, vx = scale
        return (float(vx), float(vy), 1.0)
    vz, vy, vx = scale
    return (float(vx), float(vy), float(vz))


def _synthesize_header(shape, dtype, voxel):
    """Build a valid MRC header from shape/dtype/voxel size (for foreign OME-Zarr stores)."""
    header = np.zeros((), dtype=HEADER_DTYPE).view(np.recarray)
    header.map = b"MAP "
    header.nversion = 20141
    header.machst = _mrcutils.machine_stamp_from_byte_order(header.mode.dtype.byteorder)
    header.mode = _mrcutils.mode_from_dtype(np.dtype(dtype))
    header.mapc, header.mapr, header.maps = 1, 2, 3
    header.cellb.alpha = header.cellb.beta = header.cellb.gamma = 90.0

    if len(shape) == 2:
        nz, ny, nx = 1, shape[0], shape[1]
    else:
        nz, ny, nx = shape[-3], shape[-2], shape[-1]
    header.nx = header.mx = nx
    header.ny = header.my = ny
    header.nz = header.mz = nz
    vx, vy, vz = voxel
    header.cella.x = vx * nx
    header.cella.y = vy * ny
    header.cella.z = vz * nz
    return header


def _dequantize(arr, attrs):
    """Invert lossy encoding, returning float32."""
    lossy = attrs.get(_LOSSY_ATTR)
    quant = attrs.get(_QUANT_ATTR, {})
    if lossy == "uint8":
        scale = quant["scale"]
        offset = quant["offset"]
        return (arr.astype(np.float32) / 255.0 * scale + offset).astype(np.float32)
    if lossy == "float16":
        return arr.astype(np.float32)
    return arr

# zarrfile

A drop-in, compressed replacement for the [`mrcfile`](https://github.com/ccpem/mrcfile)
Python module, backed by [Zarr](https://zarr.readthedocs.io/).

In cryo-ET, `.mrc` volumes dominate storage. A single tomogram often spawns raw / even /
odd / denoised copies plus 10–20 semantic-segmentation probability maps (float32, kept
*soft* rather than binarized) — easily **20×+ the tomogram volume per input**. `zarrfile`
keeps the exact `mrcfile` API but stores volumes as compressed Zarr, so you can shrink that
footprint by swapping one import.

```python
import zarrfile as mrcfile   # the only change

with mrcfile.new("segmentation.zarr", overwrite=True) as m:
    m.set_data(probabilities.astype("float32"))   # float32 in [0, 1]
    m.voxel_size = 10.0

with mrcfile.open("segmentation.zarr") as m:
    vol = m.data              # numpy array, bit-exact
    apix = m.voxel_size.x     # 10.0
    nz, ny, nx = m.header.nz, m.header.ny, m.header.nx
```

## What it does

- **Same API as `mrcfile`.** `open`, `new`, `mmap`, `read`, `write`, `validate`,
  `new_mmap`, `open_async`, the context-manager protocol, `.data`, `.set_data()`,
  `.voxel_size` (`.x/.y/.z`, settable from a scalar or `(x, y, z)`), and a full `.header`.
  The Zarr object subclasses `mrcfile.mrcobject.MrcObject`, so header/voxel-size/stats
  behaviour is inherited unchanged.
- **Reads both formats transparently.** The format is detected from the file (extension,
  falling back to magic bytes). Real `.mrc` files are handed straight to the installed
  `mrcfile`, so they behave *identically* — mixed `.mrc`/`.zarr` inputs just work.
- **Opens directly in viewers.** A `.zarr` output is a valid **OME-Zarr / OME-NGFF v0.4**
  directory store, so it opens in **ChimeraX** (`chimerax-ome-zarr`), **ImageJ/Fiji** and
  **napari** with no per-file conversion — the voxel size is written as the NGFF `scale`
  transform, so viewers show correct physical dimensions.
- **Full header preservation.** The complete 1024-byte MRC header is *also* serialised into
  the store, so pixel size, volume dimensions (`nx/ny/nz`), origin, cell, etc. round-trip
  losslessly — including `mrc → zarr → mrc`.
- **On-disk clarity.** `.mrc` stays real MRC (interoperable with IMOD, Warp, RELION — which
  do not read Zarr); `.zarr` is a distinct OME-Zarr store.

## Storage format flag

`new()` (and `write()`) take a `format` flag:

| `format`        | result                                                        |
|-----------------|---------------------------------------------------------------|
| `None` (default)| `.zarr` → Zarr; any other name → real MRC, name unchanged     |
| `"zarr"`        | force Zarr (`.zarr`)                                           |
| `"mrc"`         | force real MRC (`.mrc`) via `mrcfile`                          |

Without `format`, a file is written under exactly the name given: only a name ending in
`.zarr` becomes a Zarr store, and anything else (`x.mrc`, `x.mrc.gz`, `x.tmp`) is written
as MRC, as `mrcfile` would. Only an explicit `format` that contradicts the extension changes
it (`format="zarr"` for `x.mrc` writes `x.zarr`).

`overwrite=True` only ever replaces a Zarr store, an empty directory or an empty file; any
other directory or file at the path raises `ValueError` and is left alone. A directory store
is rewritten in place (the directory itself is kept), with its attributes written last; a
store without them is unfinished, and `open()` refuses it, as `mrcfile` refuses a truncated
file.

### Store layout

By default a `.zarr` is an **OME-Zarr directory store** (a folder of chunk files) so it
opens in ChimeraX / ImageJ / napari. If you instead want a single compact file for
archiving — one inode, easy to copy, but **not** openable by those viewers — pass
`store="zip"`:

```python
mrcfile.new("archive.zarr", overwrite=True, store="zip")   # single-file ZipStore
```

Both layouts are read back transparently by `open`/`mmap`/`read`.

Only a single full-resolution level is written (no multiscale pyramid); the `multiscales`
metadata block the viewers require is present with that one level.

## Compression

- **Lossless by default:** Blosc + zstd + bit-shuffle — bit-exact round-trip.
- **Lossy, opt-in per write:** `new(path, lossy="uint8")` quantises to 256 levels
  (great for probability maps in `[0, 1]`), or `lossy="float16"`. Reads dequantise back to
  `float32`. The header still describes the original float data.

```python
# soft segmentation probabilities, aggressively compressed but still non-binary
with mrcfile.new("mask.zarr", overwrite=True, lossy="uint8") as m:
    m.set_data(prob.astype("float32"))
    m.voxel_size = apix
```

## Lazy access

`mmap()` on a `.zarr` store returns a lazy Zarr array as `.data`: slicing reads and
decompresses only the touched chunks (lossless stores; lossy stores are materialised).

```python
with mrcfile.mmap("tomo.zarr") as m:
    central = m.data[m.data.shape[0] // 2]   # only the needed chunks are read
```

## Installation

```bash
pip install -e .
```

Requires `numpy`, `mrcfile`, `zarr>=2.16,<3`, `numcodecs`. (The zarr v2 line is used for
Python 3.9 compatibility.)

## Viewing

An OME-Zarr `.zarr` opens directly (no conversion step):

- **ChimeraX**: install the `chimerax-ome-zarr` bundle from the toolshed, then
  `open path/to/vol.zarr`.
- **ImageJ/Fiji**: via the OME-Zarr / N5 reader plugins (e.g. BigDataViewer → OME-Zarr, or
  the drag-and-drop OME-Zarr reader).
- **napari**: with `napari-ome-zarr` installed.

`IMOD`, `Warp` and `RELION` read MRC only — write those with `format="mrc"`.

## Notes / limits

- A `.zarr` store is **write-once**. Re-writing means a new `new(...)`; in-place partial
  writes to an existing store are not supported. This matches the common write-then-close
  usage in denoising/segmentation pipelines.
- `mode='r'` is the only supported read mode for `.zarr` stores; use `new()` to (re)write.
- The default compressor is Blosc+zstd+bit-shuffle, which the Python-based readers
  (ChimeraX, napari) decode natively. If a Java-based Fiji reader struggles with Blosc,
  re-write with a plain codec, e.g. `compressor=numcodecs.Zstd()` or `numcodecs.GZip()`.

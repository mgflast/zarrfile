[![License: BSD-3](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](https://github.com/mgflast/zarrfile/blob/master/LICENSE.txt)
[![Downloads](https://img.shields.io/pypi/dm/zarrfile)](https://pypi.org/project/zarrfile/)
![Last Commit](https://img.shields.io/github/last-commit/mgflast/zarrfile)

## zarrfile
### a compressed, drop-in replacement for mrcfile

zarrfile has the same API as [mrcfile](https://github.com/ccpem/mrcfile), but can also store volumes as compressed [Zarr](https://zarr.dev) stores. `.mrc` files are passed straight to mrcfile and behave exactly as before; `.zarr` paths are read and written as OME-Zarr stores. Used by [Ais](https://github.com/mgflast/Ais), [easymode](https://github.com/mgflast/easymode), and [Pom](https://github.com/mgflast/Pom) to read and write segmentations in either format.

### installation

```bash
pip install zarrfile
```

### usage

```python
import zarrfile as mrcfile   # the only change

# read an .mrc
with mrcfile.open("tomogram.mrc") as m:
    data = m.data
    voxel_size = m.voxel_size

# save it as .zarr
with mrcfile.new("tomogram.zarr", overwrite=True) as m:
    m.set_data(data)
    m.voxel_size = voxel_size

# read the .zarr, exactly as an .mrc
with mrcfile.open("tomogram.zarr") as m:
    print(m.data.shape, m.voxel_size.x)
```

`open`, `mmap`, `new`, `read`, and `write` work as in mrcfile; `.zarr` stores are opened read-only and rewritten with `new`. A name ending in `.zarr` is written as a Zarr store; any other name is written as MRC, exactly as mrcfile would. The full MRC header is kept inside the store, so pixel size and dimensions survive a round trip between `.mrc` and `.zarr`.

From the command line:

```bash
zarrfile convert tomogram.mrc tomogram.zarr
```

Compression is lossless (Blosc + zstd). Sparse 8-bit segmentations shrink to a small fraction of their `.mrc` size.

### zip or directory

A new `.zarr` is a single zip file by default. A directory store opens directly in napari, Fiji, and ChimeraX, but holds one file per chunk, which can exhaust a file-count quota on a cluster file system. To write directory stores instead:

```bash
export ZARRFILE_STORE=dir
```

or pass `store="dir"` (or `"zip"`) to `new` or `write`. Both kinds are read the same way. To convert a store from one kind to the other, in place:

```bash
zarrfile convert tomogram.zarr tomogram.zarr --overwrite --store zip
```

Mart So-Last, 2026 | mgflast@gmail.com

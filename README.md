[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/mgflast/zarrfile/blob/master/LICENSE.txt)
[![Downloads](https://img.shields.io/pypi/dm/zarrfile)](https://pypi.org/project/zarrfile/)
![Last Commit](https://img.shields.io/github/last-commit/mgflast/zarrfile)

## zarrfile
### a compressed, drop-in replacement for mrcfile

zarrfile has the same API as [mrcfile](https://github.com/ccpem/mrcfile), but can also store volumes as compressed [Zarr](https://zarr.dev) stores. `.mrc` files are passed straight to mrcfile and behave exactly as before; `.zarr` paths are read and written as OME-Zarr directories, which open in napari, Fiji, and ChimeraX. Used by [Ais](https://github.com/mgflast/Ais), [easymode](https://github.com/mgflast/easymode), and [Pom](https://github.com/bionanopatterning/Pom) to read and write segmentations in either format.

### installation

```bash
pip install zarrfile
```

### usage

```python
import zarrfile as mrcfile   # the only change

with mrcfile.new("tomo__ribosome.zarr", overwrite=True) as m:
    m.set_data(segmentation)
    m.voxel_size = 10.0

with mrcfile.open("tomo__ribosome.zarr") as m:   # or a .mrc
    data = m.data
    apix = m.voxel_size.x
```

`open`, `mmap`, `new`, `read`, and `write` work as in mrcfile; `.zarr` stores are opened read-only and rewritten with `new`. A name ending in `.zarr` is written as a Zarr store; any other name is written as MRC, exactly as mrcfile would. The full MRC header is kept inside the store, so pixel size and dimensions survive a round trip between `.mrc` and `.zarr`.

Compression is lossless (Blosc + zstd). Sparse 8-bit segmentations shrink to a small fraction of their `.mrc` size.

## See our other tools

<p align="center">
  <a href="https://github.com/bionanopatterning/Ais"><img src="https://github.com/bionanopatterning/Ais/raw/master/docs/res/ais_banner.png" width="32%"></a>
  <a href="https://github.com/mgflast/easymode"><img src="https://github.com/mgflast/easymode/raw/master/assets/easymode_banner.png" width="32%"></a>
  <a href="https://github.com/bionanopatterning/Pom"><img src="https://github.com/bionanopatterning/Pom/raw/main/docs/res/pom_banner.png" width="32%"></a>
</p>

Mart So-Last, 2026 | mgflast@gmail.com

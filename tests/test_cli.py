import os

import numpy as np
import mrcfile
import pytest

import zarrfile
from zarrfile._cli import main


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int8, np.uint16])
def test_convert_mrc_zarr_mrc(tmp_path, dtype):
    data = (np.arange(4 * 5 * 6).reshape(4, 5, 6) % 100).astype(dtype)
    src, mid, out = (str(tmp_path / n) for n in ("in.mrc", "mid.zarr", "out.mrc"))
    with mrcfile.new(src) as m:
        m.set_data(data)
        m.voxel_size = (5.0, 5.0, 9.0)
        m.header.origin = (1.0, 2.0, 3.0)

    main(["convert", src, mid])
    main(["convert", mid, out])

    with mrcfile.open(src) as a, mrcfile.open(out) as b:
        assert b.data.dtype == a.data.dtype
        np.testing.assert_array_equal(a.data, b.data)
        assert b.voxel_size == a.voxel_size
        assert b.header.origin == a.header.origin


def test_convert_refuses_existing_output(tmp_path):
    src, dst = str(tmp_path / "in.mrc"), str(tmp_path / "out.zarr")
    mrcfile.write(src, np.zeros((3, 3, 3), np.float32))
    main(["convert", src, dst])
    with pytest.raises(SystemExit):
        main(["convert", src, dst])
    main(["convert", src, dst, "--overwrite"])
    assert zarrfile.read(dst).shape == (3, 3, 3)


def test_convert_truncated_input(tmp_path):
    src = tmp_path / "in.mrc"
    mrcfile.write(str(src), np.ones((20, 20, 20), np.float32))
    src.write_bytes(src.read_bytes()[:2000])
    with pytest.raises(SystemExit):
        main(["convert", str(src), str(tmp_path / "out.zarr")])
    assert not (tmp_path / "out.zarr").exists()


def test_convert_store_argument(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARRFILE_STORE", "zip")
    path = str(tmp_path / "v.zarr")
    data = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    zarrfile.write(path, data, voxel_size=4.0)
    main(["convert", path, path, "--overwrite", "--store", "dir"])     # in place, zip -> directory
    assert os.path.isdir(path)
    main(["convert", path, path, "--overwrite", "--store", "zip"])     # and back
    assert os.path.isfile(path)
    np.testing.assert_array_equal(zarrfile.read(path), data)
    assert float(zarrfile.open(path).voxel_size.x) == 4.0

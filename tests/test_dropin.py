"""Drop-in parity tests: zarrfile must behave like mrcfile for the surface easymode uses.

Run with:  pytest -q
"""

import json
import numpy as np
import os

import mrcfile
import pytest

import zarrfile


def _du(path):
    """Bytes on disk for a file or a directory-store tree."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f))
               for r, _, files in os.walk(path) for f in files)


@pytest.fixture
def vol():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((12, 34, 30)) * 5.0).astype(np.float32)


@pytest.fixture
def prob():
    rng = np.random.default_rng(1)
    return rng.random((10, 20, 24)).astype(np.float32)  # soft probabilities in [0, 1]


# --- core round-trip ------------------------------------------------------------------

def test_lossless_roundtrip_and_voxel_size(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = (7.5, 7.5, 12.0)

    with zarrfile.open(path) as m:
        assert m.data.dtype == np.float32
        assert m.data.shape == vol.shape
        np.testing.assert_array_equal(m.data, vol)          # bit-exact
        assert float(m.voxel_size.x) == pytest.approx(7.5)
        assert float(m.voxel_size.z) == pytest.approx(12.0)


def test_scalar_voxel_size(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = 10.0
    with zarrfile.open(path) as m:
        assert float(m.voxel_size.x) == pytest.approx(10.0)


def test_header_dimensions_preserved(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = 10.0
    with zarrfile.open(path, header_only=True) as m:
        assert (int(m.header.nz), int(m.header.ny), int(m.header.nx)) == vol.shape
        assert float(m.voxel_size.x) == pytest.approx(10.0)


def test_read_returns_bare_array(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
    out = zarrfile.read(path)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, vol)


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16, np.int8, np.uint8])
def test_dtype_matches_mrcfile(tmp_path, dtype):
    # Drop-in parity: zarrfile must store/return exactly what real mrcfile would.
    # (e.g. MRC has no uint8 mode, so both promote uint8 -> uint16.)
    data = (np.arange(2 * 3 * 4).reshape(2, 3, 4) % 7).astype(dtype)
    zpath = str(tmp_path / "d.zarr")
    mpath = str(tmp_path / "d.mrc")
    with zarrfile.new(zpath, overwrite=True) as m:
        m.set_data(data)
    with mrcfile.new(mpath, overwrite=True) as m:
        m.set_data(data)
    with zarrfile.open(zpath) as z, mrcfile.open(mpath) as r:
        assert z.data.dtype == r.data.dtype
        np.testing.assert_array_equal(z.data, r.data)


def test_2d_data(tmp_path):
    img = np.random.default_rng(2).standard_normal((40, 50)).astype(np.float32)
    path = str(tmp_path / "img.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(img)
    np.testing.assert_array_equal(zarrfile.read(path), img)


# --- mmap / lazy ----------------------------------------------------------------------

def test_mmap_slicing(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
    with zarrfile.mmap(path, mode="r", permissive=True) as m:
        assert m.data.shape == vol.shape
        z0, z1 = 3, 8
        chunk = np.asarray(m.data[z0:z1], dtype=np.float32)
        np.testing.assert_array_equal(chunk, vol[z0:z1])


# --- lossy ----------------------------------------------------------------------------

def test_lossy_uint8_is_close(tmp_path, prob):
    path = str(tmp_path / "p.zarr")
    with zarrfile.new(path, overwrite=True, lossy="uint8") as m:
        m.set_data(prob)
        m.voxel_size = 10.0
    with zarrfile.open(path) as m:
        assert m.data.dtype == np.float32
        assert np.abs(m.data - prob).max() < 1.0 / 255 + 1e-6   # within one quant step
        assert float(m.voxel_size.x) == pytest.approx(10.0)


def test_lossy_smaller_than_lossless(tmp_path, prob):
    lossless = str(tmp_path / "ll.zarr")
    lossy = str(tmp_path / "ly.zarr")
    with zarrfile.new(lossless, overwrite=True) as m:
        m.set_data(prob)
    with zarrfile.new(lossy, overwrite=True, lossy="uint8") as m:
        m.set_data(prob)
    assert _du(lossy) < _du(lossless)


# --- OME-NGFF layout ------------------------------------------------------------------

def test_ome_zarr_directory_layout(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True, store="dir") as m:
        m.set_data(vol)
        m.voxel_size = (7.5, 7.5, 12.0)

    # It is a directory store with an NGFF group and the level-0 array.
    assert os.path.isdir(path)
    assert os.path.isdir(os.path.join(path, "0"))
    zattrs = json.load(open(os.path.join(path, ".zattrs")))
    ms = zattrs["multiscales"][0]
    assert ms["version"] == "0.4"
    assert [a["name"] for a in ms["axes"]] == ["z", "y", "x"]
    assert [a["unit"] for a in ms["axes"]] == ["angstrom"] * 3
    assert ms["datasets"][0]["path"] == "0"
    # NGFF scale (z, y, x) must equal the voxel size, so viewers show physical dims.
    scale = ms["datasets"][0]["coordinateTransformations"][0]["scale"]
    assert scale == pytest.approx([12.0, 7.5, 7.5])


def test_ome_zarr_reads_via_ome_zarr_py(tmp_path, vol):
    # Optional: only runs if ome-zarr-py (used by the ChimeraX/napari plugins) is present.
    ome_io = pytest.importorskip("ome_zarr.io")
    ome_reader = pytest.importorskip("ome_zarr.reader")
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True, store="dir") as m:
        m.set_data(vol)
        m.voxel_size = 8.0
    node = list(ome_reader.Reader(ome_io.parse_url(path, mode="r"))())[0]
    assert np.array_equal(np.asarray(node.data[0]), vol)


def test_store_zip_is_single_file(tmp_path, vol):
    path = str(tmp_path / "v.zarr")
    with zarrfile.new(path, overwrite=True, store="zip") as m:
        m.set_data(vol)
        m.voxel_size = 10.0
    assert os.path.isfile(path)                     # single file, not a directory
    with zarrfile.open(path) as m:                  # and we can still read it back
        np.testing.assert_array_equal(m.data, vol)
        assert float(m.voxel_size.x) == pytest.approx(10.0)


# --- format flag / dispatch -----------------------------------------------------------

def test_unrecognised_name_is_written_as_mrc_unchanged(tmp_path, vol):
    # Only a name ending in .zarr becomes a Zarr store; anything else is written as MRC under
    # exactly the name given, as mrcfile would.
    for name in ("out", "out.tmp", "out.mrc.gz"):
        with zarrfile.new(str(tmp_path / name), overwrite=True) as m:
            m.set_data(vol)
        assert (tmp_path / name).is_file()
        assert not (tmp_path / (name + ".zarr")).exists()
        np.testing.assert_array_equal(mrcfile.read(str(tmp_path / name)), vol)


def test_directory_store_rewritten_in_place(tmp_path, vol):
    # Overwriting keeps the directory, so an exclusive os.mkdir by someone else keeps failing.
    path = str(tmp_path / "claim.zarr")
    os.mkdir(path)
    inode = os.stat(path).st_ino
    for _ in range(2):
        with zarrfile.new(path, overwrite=True, store="dir") as m:
            m.set_data(vol)
    assert os.stat(path).st_ino == inode
    np.testing.assert_array_equal(zarrfile.read(path), vol)


def test_unfinished_store_is_refused(tmp_path, vol):
    path = str(tmp_path / "partial.zarr")
    with zarrfile.new(path, overwrite=True, store="dir") as m:
        m.set_data(vol)
    os.remove(os.path.join(path, ".zattrs"))   # the attributes are written last
    with pytest.raises(ValueError):
        zarrfile.open(path)


def test_interrupted_write_is_not_retried(tmp_path, vol, monkeypatch):
    # A write interrupted in close() (e.g. SIGTERM) must not come back from __del__ after the
    # caller removed the store.
    import gc, shutil, zarr
    path = str(tmp_path / "claim.zarr")

    def interrupted(*a, **k):
        raise SystemExit(1)
    monkeypatch.setattr(zarr.hierarchy.Group, "array", interrupted)
    m = zarrfile.new(path, overwrite=True, store="dir")
    m.set_data(vol)
    with pytest.raises(SystemExit):
        m.close()
    monkeypatch.undo()
    shutil.rmtree(path)
    del m
    gc.collect()
    assert not os.path.exists(path)


def test_overwrite_never_deletes_other_data(tmp_path, vol):
    path = tmp_path / "dataset.zarr"
    (path / "raw").mkdir(parents=True)
    (path / "raw" / "keep.txt").write_text("x")
    with pytest.raises(ValueError):
        zarrfile.new(str(path), overwrite=True)
    assert (path / "raw" / "keep.txt").exists()


def test_explicit_mrc_format_writes_real_mrc(tmp_path, vol):
    path = str(tmp_path / "real.mrc")
    with zarrfile.new(path, overwrite=True, format="mrc") as m:
        m.set_data(vol)
        m.voxel_size = 10.0
    # A genuine mrcfile can read it back.
    with mrcfile.open(path) as m:
        np.testing.assert_array_equal(m.data, vol)
        assert float(m.voxel_size.x) == pytest.approx(10.0)


def test_mrc_extension_passthrough(tmp_path, vol):
    # Writing .mrc without a format flag should produce a real MRC (extension wins).
    path = str(tmp_path / "p.mrc")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = 10.0
    with mrcfile.open(path) as ref, zarrfile.open(path) as got:
        np.testing.assert_array_equal(got.data, ref.data)
        assert float(got.voxel_size.x) == float(ref.voxel_size.x)


def test_overwrite_guard(tmp_path, vol):
    path = str(tmp_path / "g.zarr")
    with zarrfile.new(path, overwrite=True) as m:
        m.set_data(vol)
    with pytest.raises(ValueError):
        zarrfile.new(path, overwrite=False)


# --- mrc <-> zarr fidelity ------------------------------------------------------------

def test_mrc_to_zarr_to_mrc_roundtrip(tmp_path, vol):
    mrc_in = str(tmp_path / "in.mrc")
    with mrcfile.new(mrc_in, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = (5.0, 5.0, 9.0)

    # mrc -> zarr
    zarr_path = str(tmp_path / "mid.zarr")
    with zarrfile.open(mrc_in) as src, zarrfile.new(zarr_path, overwrite=True) as dst:
        dst.set_data(src.data)
        dst.voxel_size = src.voxel_size

    # zarr -> mrc
    mrc_out = str(tmp_path / "out.mrc")
    with zarrfile.open(zarr_path) as src, zarrfile.new(mrc_out, overwrite=True, format="mrc") as dst:
        dst.set_data(src.data)
        dst.voxel_size = src.voxel_size

    with mrcfile.open(mrc_in) as a, mrcfile.open(mrc_out) as b:
        np.testing.assert_array_equal(a.data, b.data)
        assert float(a.voxel_size.x) == pytest.approx(float(b.voxel_size.x))
        assert float(a.voxel_size.z) == pytest.approx(float(b.voxel_size.z))


def test_default_store_is_one_zip_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ZARRFILE_STORE", raising=False)
    path = str(tmp_path / "v.zarr")
    data = np.zeros((40, 300, 300), np.int8)
    data[5:10, 100:200, 100:200] = 100
    zarrfile.write(path, data, voxel_size=10.0)
    assert os.path.isfile(path) and zarrfile.default_store() == "zip"
    np.testing.assert_array_equal(zarrfile.read(path), data)
    assert float(zarrfile.open(path).voxel_size.x) == pytest.approx(10.0)


def test_store_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARRFILE_STORE", "dir")
    path = str(tmp_path / "v.zarr")
    zarrfile.write(path, np.ones((4, 4, 4), np.float32))
    assert os.path.isdir(path)
    zarrfile.write(path, np.ones((4, 4, 4), np.float32), overwrite=True, store="zip")   # argument wins
    assert os.path.isfile(path)
    monkeypatch.setenv("ZARRFILE_STORE", "tar")
    with pytest.raises(ValueError):
        zarrfile.new(str(tmp_path / "w.zarr"))


def test_empty_chunks_are_not_written(tmp_path):
    path = str(tmp_path / "v.zarr")
    data = np.zeros((256, 256, 256), np.int8)
    data[:10, :10, :10] = 7                     # one of the 8 chunks holds anything
    zarrfile.write(path, data, store="dir")
    chunk_files = [f for _, _, fs in os.walk(os.path.join(path, "0")) for f in fs if not f.startswith(".")]
    assert len(chunk_files) == 1
    np.testing.assert_array_equal(zarrfile.read(path), data)


def test_zip_replaces_directory_store_and_claim_file(tmp_path):
    path = str(tmp_path / "v.zarr")
    zarrfile.write(path, np.ones((4, 4, 4), np.float32), store="dir")
    zarrfile.write(path, np.full((4, 4, 4), 2, np.float32), overwrite=True, store="zip")
    assert os.path.isfile(path) and zarrfile.read(path)[0, 0, 0] == 2
    claim = str(tmp_path / "claim.zarr")
    open(claim, "xb").close()                    # an exclusive claim, as Ais and easymode make it
    zarrfile.write(claim, np.ones((4, 4, 4), np.float32), overwrite=True, store="zip")
    assert zarrfile.read(claim).shape == (4, 4, 4)

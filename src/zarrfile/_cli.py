"""Command line: zarrfile convert in.mrc out.zarr"""

import argparse
import sys

import zarrfile


def convert(src, dst, overwrite=False, store=None):
    """Copy a volume between formats; the output format follows the name (.zarr or MRC). store:
    'zip' or 'dir' for a .zarr output (None: zarrfile.default_store())."""
    with zarrfile.open(src, permissive=True) as m:
        if m.data is None:
            raise ValueError("could not read data from {} (truncated file?)".format(src))
        with zarrfile.new(dst, overwrite=overwrite, store=store) as out:
            out.set_data(m.data)
            out.voxel_size = m.voxel_size
            out.header.origin = m.header.origin


def main(argv=None):
    parser = argparse.ArgumentParser(prog="zarrfile")
    parser.add_argument("--version", action="version", version=zarrfile.__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("convert", help="convert a volume between .mrc and .zarr, e.g. zarrfile convert in.mrc out.zarr")
    p.add_argument("input")
    p.add_argument("output", help="a name ending in .zarr is written as Zarr, any other name as MRC")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--store", choices=("zip", "dir"), default=None,
                   help="for a .zarr output: one zip file or a directory store (default: $ZARRFILE_STORE, else zip)")
    args = parser.parse_args(argv)

    try:
        convert(args.input, args.output, overwrite=args.overwrite, store=args.store)
    except (OSError, ValueError) as e:
        print("zarrfile: {}".format(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

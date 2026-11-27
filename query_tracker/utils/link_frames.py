"""
Collect all video frame folders across batches into a flat output directory,
by COPY (default, optionally resizing) or by SYMLINK (--symlink).

Usage:
    python3 utils/link_frames.py <root> <output_dir> [--size 512] [--quality 85]
    python3 utils/link_frames.py <root> <output_dir> --symlink

Example:
    python3 utils/link_frames.py /data/molmospaces /data/all_frames --size 512
    python3 utils/link_frames.py /data/synth /data/all_frames --symlink

Scans root/batch_*/output/step1_frames/ and gathers each video subfolder
into output_dir.

COPY vs SYMLINK
-----------------------------------------------------------------------
--symlink creates per-FRAME symlinks (not one link per video directory), so
the flat tree has the same shape either way and a later partial-copy resume
can still count files per video. It costs no disk and no time, which is the
point when the source is already at training resolution.

The tradeoff: a symlinked tree is only as durable as the source. If the
source is purged, moved, or lives on scratch that gets cleaned, every link
dangles and downstream code sees it as MISSING FRAMES, not as an error --
which is exactly the failure mode that is hardest to attribute. Links are
absolute (resolved from the source path) so the output dir itself can move;
the source cannot. Use --symlink for scratch/throwaway assembly, and copy
for anything that must outlive the source.

--size requires a real copy (it re-encodes), so it cannot combine with
--symlink.

Skips already-complete videos; redoes partial ones (resume support).
"""

import argparse
import os
import shutil
from pathlib import Path

from PIL import Image


def copy_video(src: Path, dst: Path, size: int | None, quality: int) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for frame in sorted(src.iterdir()):
        if not frame.is_file():
            continue
        out = dst / frame.name
        if size is not None:
            img = Image.open(frame)
            img.thumbnail((size, size), Image.LANCZOS)
            img.save(out, quality=quality, optimize=True)
        else:
            shutil.copy2(frame, out)


def symlink_video(src: Path, dst: Path) -> None:
    """One symlink per frame file, pointing at the ABSOLUTE source path.

    Absolute so the output directory can be moved or referenced through a
    different path without breaking; the source still cannot move.
    """
    dst.mkdir(parents=True, exist_ok=True)
    src_abs = src.resolve()
    for frame in sorted(src.iterdir()):
        if not frame.is_file():
            continue
        out = dst / frame.name
        # An existing entry may be a stale link from an interrupted run, so
        # clear it first -- os.symlink raises FileExistsError otherwise, and
        # lexists() (not exists()) is what detects a DANGLING link.
        if out.is_symlink() or os.path.lexists(out):
            out.unlink()
        out.symlink_to(src_abs / frame.name)


def link_frames(root: Path, output_dir: Path, size: int | None, quality: int,
                symlink: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("batch_"))
    if not batch_dirs:
        print(f"[ERROR] No batch_* subdirectories found in {root}")
        return

    verb = "symlinking" if symlink else "copying"
    jobs = []
    n_complete = 0
    n_dangling = 0
    for batch_dir in batch_dirs:
        frames_root = batch_dir / "output" / "step1_frames"
        if not frames_root.exists():
            print(f"[SKIP] {batch_dir.name}: no step1_frames directory")
            continue
        for video_dir in sorted(d for d in frames_root.iterdir() if d.is_dir()):
            dst = output_dir / video_dir.name
            if dst.exists():
                src_count = sum(1 for f in video_dir.iterdir() if f.is_file())
                # is_file() FOLLOWS symlinks, so a dangling link is NOT
                # counted here. A broken entry must therefore be detected
                # separately: when a source frame disappears, src_count
                # drops in step with dst_count and the two still match, so
                # a count comparison ALONE reports such a video as
                # complete while leaving a dead link in the tree.
                dst_count = sum(1 for f in dst.iterdir() if f.is_file())
                broken = sum(1 for f in dst.iterdir()
                             if f.is_symlink() and not f.exists())
                if broken:
                    n_dangling += 1
                    print(f"  [RESUME] {video_dir.name}: {broken} dangling "
                          f"link(s) ({dst_count}/{src_count} resolve), re-{verb}")
                elif src_count == dst_count:
                    n_complete += 1
                    continue
                else:
                    print(f"  [RESUME] {video_dir.name}: incomplete "
                          f"({dst_count}/{src_count} files), re-{verb}")
                shutil.rmtree(dst)
            jobs.append((video_dir, dst))

    if n_complete:
        print(f"Resuming: {n_complete} videos already complete, {len(jobs)} remaining")
    if n_dangling:
        print(f"NOTE: {n_dangling} video(s) had dangling symlinks -- their "
              f"source had moved or been purged.")

    if not jobs:
        print("Nothing to do.")
        return

    if symlink:
        print(f"Symlinking {len(jobs)} videos (absolute links into {root})")
    elif size:
        print(f"Resizing longest edge to {size}px, quality={quality}")
    n_done = 0
    total = len(jobs)
    for src, dst in jobs:
        if symlink:
            symlink_video(src, dst)
        else:
            copy_video(src, dst, size, quality)
        n_done += 1
        remaining = total - n_done
        print(f"  [DONE] {src.name} ({remaining} videos remaining)")

    done_word = "symlinked" if symlink else "copied"
    print(f"\nDone: {n_done} {done_word}, {n_complete} already complete -> {output_dir}")
    if symlink:
        print(f"Links point into {root.resolve()} -- if that path is purged or "
              f"moved, downstream code will see MISSING FRAMES.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gather video frame folders into a flat directory, by copy or symlink")
    parser.add_argument("root", help="Root folder containing batch_* subdirectories")
    parser.add_argument("output_dir", help="Flat output directory to populate")
    parser.add_argument(
        "--symlink", action="store_true",
        help="Create per-frame symlinks instead of copying: no disk cost, but "
             "the tree breaks if the source is moved or purged (downstream "
             "code then sees missing frames). Cannot combine with --size.",
    )
    parser.add_argument(
        "--size", type=int, default=None,
        help="Resize frames so the longest edge is this many pixels (e.g. 256 or 512). "
             "Omit to copy at original resolution.",
    )
    parser.add_argument(
        "--quality", type=int, default=85,
        help="JPEG quality for resized output, 1-95 (default: 85)",
    )
    args = parser.parse_args()

    if args.symlink and args.size is not None:
        parser.error("--symlink cannot combine with --size: resizing re-encodes "
                     "each frame, which requires writing a real file. Drop "
                     "--size to symlink, or drop --symlink to resize.")

    link_frames(Path(args.root), Path(args.output_dir), args.size, args.quality,
                symlink=args.symlink)


if __name__ == "__main__":
    main()

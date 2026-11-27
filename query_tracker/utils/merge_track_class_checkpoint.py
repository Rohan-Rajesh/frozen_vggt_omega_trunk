"""
Fold a train_track_class.py head checkpoint into a full QueryTracker
checkpoint, so inference tools (visualize.py, export_mvsam3d.py, eval.py)
can load one file.

train_track_class.py trains ONLY TrackClassHead and saves only its weights,
because the box branch is frozen and re-saving it every run would be waste.
But every inference entry point expects a single QueryTracker checkpoint
containing both. This merges them.

Usage:
    python -m query_tracker.utils.merge_track_class_checkpoint \
        --base-checkpoint ./query_tracker_out_phase1b/query_tracker_step10000.pt \
        --track-class-checkpoint ./track_class_out/track_class_head_best.pt \
        --output ./query_tracker_merged.pt
"""

import argparse

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-checkpoint", required=True,
                   help="Phase-1b QueryTracker checkpoint (supplies the box branch).")
    p.add_argument("--track-class-checkpoint", required=True,
                   help="train_track_class.py output (track_class_head_best.pt).")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    base = torch.load(args.base_checkpoint, map_location="cpu")
    head = torch.load(args.track_class_checkpoint, map_location="cpu")
    if "track_class_head" not in head:
        raise ValueError(
            f"{args.track_class_checkpoint} has no 'track_class_head' key -- is this a "
            f"train_track_class.py checkpoint?"
        )

    model_state = dict(base["model"])
    # Drop any stale head weights first, so this is a replace rather than a
    # partial overwrite (a leftover key from a differently-shaped head would
    # otherwise survive and fail load_state_dict later).
    model_state = {k: v for k, v in model_state.items() if not k.startswith("track_class_head.")}
    for k, v in head["track_class_head"].items():
        model_state[f"track_class_head.{k}"] = v

    merged = dict(base)
    merged["model"] = model_state
    merged["track_class_source"] = {
        "checkpoint": args.track_class_checkpoint,
        "step": head.get("step"),
        "val_auroc": head.get("val_auroc"),
        "val_separation": head.get("val_separation"),
    }
    torch.save(merged, args.output)

    n_head = sum(1 for k in model_state if k.startswith("track_class_head."))
    print(f"Merged {n_head} track_class_head.* tensors into {args.output}")
    print(f"  base step={base.get('step')}  head step={head.get('step')}  "
          f"val_auroc={head.get('val_auroc')}")


if __name__ == "__main__":
    main()


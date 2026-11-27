#!/usr/bin/env python3
"""Strip non-video-computable columns from a joined label-study JSONL.

The joined tables mix three kinds of columns:

  1. gt_*            -- measured from the ground-truth Blender mesh. Requires
                        knowing the object's FULL surface, including the parts
                        the camera never saw. Unknowable at inference.
  2. pipeline-stage  -- decisions the pipeline MADE (stage_reached, step6_status,
                        gate_failures, is_suitable, ...). Downstream of the thing
                        we are trying to predict, not an input to it.
  3. everything else -- measured from the video / mask track. These are the only
                        columns a video-only head could actually see.

This keeps (3) plus the target column, so the diagnostic's multivariate bound
reflects what a video-only model could reach rather than the label predicting
itself through near-duplicate ground-truth fields.

Rows whose target is missing/empty are dropped (they never matched a GT object).
"""
import argparse
import json
import sys

# Pipeline-internal decisions. Prefix match, so "step6_status",
# "step6_reason", etc. are all caught by the "step" entries.
STAGE_PREFIXES = (
    "stage_reached",
    "step1_", "step2_", "step3_", "step4_", "step5_", "step6_",
    "gate_", "gated_",
    "judge_",
    "sent_to_mesh",
    "completeness_score",
    "is_suitable",
    "mesh_", "glb_", "trellis_", "mvsam",
    "vlm_",
)

# Join bookkeeping: identifiers and match-quality columns. Not video content.
# geom_box_iou / geom_gt describe how well the approximate GT match worked --
# using them would leak match quality, which correlates with track quality.
JOIN_FIELDS = {
    "batch_id", "video", "obj_id", "gt_id", "gt_asset", "gt_category",
    "gt_name", "rle_json", "description", "geom_gt", "geom_box_iou",
    "match_method", "match_source",
}


def is_video_computable(key: str, target: str, keep_gt: bool) -> bool:
    if key == target:
        return True
    k = key.lower()
    if not keep_gt and k.startswith("gt_"):
        return False
    if key in JOIN_FIELDS:
        return False
    if any(k.startswith(p) for p in STAGE_PREFIXES):
        return False
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, help="joined .jsonl input")
    p.add_argument("--out", required=True, help="filtered .jsonl output")
    p.add_argument("--target", default="gt_surface_visibility_fraction",
                   help="label column; always kept, never filtered")
    p.add_argument("--keep-gt", action="store_true",
                   help="keep gt_* columns (for comparison runs only -- these "
                        "are NOT available at inference)")
    p.add_argument("--require-field", action="append", default=[],
                   help="also drop rows where this field is missing/empty "
                        "(repeatable), e.g. --require-field rle_json")
    p.add_argument("--drop-constant", action="store_true", default=True,
                   help="drop columns with a single distinct value (default on); "
                        "they cannot carry signal but still inflate the "
                        "multivariate fit's column count")
    p.add_argument("--keep-constant", dest="drop_constant", action="store_false")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    n_read = n_kept = 0
    n_no_target = 0
    n_missing_req = 0
    dropped_keys: set[str] = set()
    kept_keys: set[str] = set()

    # Pass 1: select surviving rows and record each kept column's distinct
    # values (capped -- we only need to know "more than one").
    surviving: list[dict] = []
    seen_vals: dict[str, set] = {}

    with open(args.inp) as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_read += 1
            row = json.loads(line)

            tgt = row.get(args.target)
            if tgt is None or tgt == "":
                n_no_target += 1
                continue

            if any(row.get(f) in (None, "", [], {}) for f in args.require_field):
                n_missing_req += 1
                continue

            out = {}
            for k, v in row.items():
                if is_video_computable(k, args.target, args.keep_gt):
                    out[k] = v
                    kept_keys.add(k)
                    s = seen_vals.setdefault(k, set())
                    if len(s) < 2:
                        try:
                            s.add(v if isinstance(v, (str, int, float, bool, type(None)))
                                  else json.dumps(v, sort_keys=True))
                        except TypeError:
                            s.add("<unhashable>")
                else:
                    dropped_keys.add(k)

            surviving.append(out)

    # Columns with a single distinct value across surviving rows carry no
    # signal. Never drop the target itself.
    constant_keys = set()
    if args.drop_constant:
        constant_keys = {k for k, s in seen_vals.items()
                         if len(s) <= 1 and k != args.target}
        kept_keys -= constant_keys
        dropped_keys |= constant_keys

    # Pass 2: write.
    with open(args.out, "w") as fout:
        for out in surviving:
            if constant_keys:
                out = {k: v for k, v in out.items() if k not in constant_keys}
            fout.write(json.dumps(out) + "\n")
            n_kept += 1

    if not args.quiet:
        w = sys.stderr
        print(f"read            {n_read}", file=w)
        print(f"dropped (no target)      {n_no_target}", file=w)
        if args.require_field:
            print(f"dropped (missing required) {n_missing_req}", file=w)
        print(f"kept            {n_kept}", file=w)
        print(f"\ncolumns kept ({len(kept_keys)}):", file=w)
        for k in sorted(kept_keys):
            tag = "  <-- TARGET" if k == args.target else ""
            print(f"  {k}{tag}", file=w)
        print(f"\ncolumns dropped ({len(dropped_keys)}):", file=w)
        for k in sorted(dropped_keys):
            tag = "  (constant)" if k in constant_keys else ""
            print(f"  {k}{tag}", file=w)
        print(f"\nwrote {args.out}", file=w)

    if n_kept == 0:
        print("\nERROR: 0 rows kept -- is --target spelled right?", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


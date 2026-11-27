"""
How much of a candidate label do the PIPELINE'S OWN recorded quantities
explain?

WHETHER THIS IS A CEILING DEPENDS ON THE LABEL -- READ THIS FIRST
---------------------------------------------------------------------
This script measures what a set of recorded scalars explains. That is a
ceiling on a video-only head ONLY when those scalars plausibly dominate
what video offers -- i.e. when the label has no video-side cause.

  * Label with no video-side cause (a VLM grading a hallucinated mesh
    against a text description): the pipeline's measurements are a fair
    stand-in for perfect features. A low number is strong evidence that
    no input-side feature will help. STOP.

  * Label determined by video content (observed surface fraction, which
    the camera trajectory and object shape fix): a low number means the
    SCALARS are impoverished, not the video. One scalar summarizing a
    whole trajectory cannot distinguish a smooth orbit from
    jitter-and-return, nor encode object shape. Treat the number as a
    FLOOR and measure the real feature path instead
    (probe_aggregator_regression.py).

Misreading the second case as the first will kill a label that is
genuinely learnable.

WHY THIS IS THE RIGHT NEXT MEASUREMENT
---------------------------------------------------------------------
Measured so far: three feature sets (8 geometric, +8 appearance, +4
depth-confidence) all plateau at ~0.62-0.68 val AUROC, and training on a
single source is WORSE (0.615) than on the merged set (0.679) -- so the
plateau is not caused by pooling two pipelines' differing standards.

What remains is a question about the LABEL, not the model: the judge sees
the RECONSTRUCTION OUTPUT (mesh, texture, multi-view consistency), while
the head sees only input video. If the verdict is largely determined by
quantities measurable BEFORE reconstruction -- camera coverage of the
object, track length, mask quality -- then better input features can reach
it, and the ones aligned with those quantities are worth building. If the
verdict is mostly driven by post-reconstruction information, no input-side
feature will close the gap and the head should be treated as a soft prior
rather than a gate.

objects.jsonl records the pipeline's intermediate measurements per object.
This script finds every numeric/boolean field in it and reports each
field's univariate AUROC against the accept/reject label, plus a simple
multivariate fit. Read it as follows:

  * Some field at AUROC >= 0.85
        The verdict is largely a function of that quantity. If it is
        computable from input video (e.g. angular coverage, from camera
        poses), building the corresponding feature is the clear next step.

  * Best field 0.65-0.85, several fields contributing
        Partially predictable. A multivariate number near the top tells
        you what a well-fed head could reach.

  * Everything near 0.5-0.6, multivariate no better
        The pipeline's OWN pre-reconstruction measurements do not predict
        its verdict either. The judgement is then driven by information
        that appears only after reconstruction, and ~0.68 from video is
        close to what is available. This is the outcome that says stop
        adding features.

NOTE ON WHAT THIS IS NOT: a field recorded AFTER the judge ran (a mesh
score, a final tag) will trivially predict the label without being usable
at inference. Fields are therefore reported with their names so each can
be judged for availability, and obvious post-hoc fields are flagged.

Usage:
    python -m query_tracker.utils.diagnose_label_predictability \
        --objects-jsonl /path/to/objects.jsonl
"""

import argparse
import json
import math
from collections import Counter

PRE_RECONSTRUCTION_HINTS = (
    "angular", "span", "visible", "coverage", "frames", "area", "mask",
    "track", "bbox", "box", "size", "px", "pixel", "duration", "length",
    "occl", "blur", "sharp", "motion", "view",
)
POST_RECONSTRUCTION_HINTS = (
    "mesh", "texture", "vertex", "face", "render", "judge", "score",
    "gaussian", "splat", "recon", "chamfer", "psnr", "ssim", "lpips",
)


def auroc(pairs: list[tuple[float, int]]) -> float:
    """Rank-based AUROC over (value, label) pairs, ties averaged."""
    pos = sum(1 for _, y in pairs if y == 1)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    pairs = sorted(pairs, key=lambda t: t[0])
    # average ranks within tie groups, so a constant field scores 0.5
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    s = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    return (s - pos * (pos + 1) / 2) / (pos * neg)


def flatten_categorical(obj, prefix="", out=None):
    """Non-numeric string leaves, as {dotted.path: value}.

    Kept separate from flatten() because these need one-hot expansion
    rather than a numeric cast -- see flatten()'s note on false ordering.
    """
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten_categorical(v, f"{prefix}{k}.", out)
    elif isinstance(obj, str):
        t = obj.strip()
        try:
            float(t)
        except ValueError:
            if t:
                out[prefix.rstrip(".")] = t
    return out


def flatten(obj, prefix="", out=None):
    """Numeric/boolean leaves of a nested dict, as {dotted.path: float}.

    Lists are summarized by length only: their element semantics vary by
    field and a length is the one comparable scalar.
    """
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}{k}.", out)
    elif isinstance(obj, list):
        out[prefix.rstrip(".") + ".__len__"] = float(len(obj))
    elif isinstance(obj, bool):
        out[prefix.rstrip(".")] = float(obj)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if math.isfinite(float(obj)):
            out[prefix.rstrip(".")] = float(obj)
    elif isinstance(obj, str):
        # Strings are common in this pipeline's output and several carry
        # real signal -- completeness_score is written as "0"/"3"/"5", and
        # is_suitable as "YES"/"NO". Skipping them (as an earlier version
        # did) hid a third of the fields from the ranking.
        #
        # A numeric-looking string is taken at its value. Everything else
        # is left to the CATEGORICAL pass in main(), which one-hot expands
        # low-cardinality fields: an arbitrary string->number mapping here
        # would impose a false ordering (e.g. "orbital" < "static") that a
        # rank-based AUROC would then read as meaningful.
        t = obj.strip()
        try:
            v = float(t)
        except ValueError:
            return out
        if math.isfinite(v):
            out[prefix.rstrip(".")] = v
    return out


def logistic_auroc(rows, fields, labels, iters=400, lr=0.5):
    """Plain-GD logistic regression AUROC, standardized features.

    A multivariate reference point: if no single field predicts well but
    the combination does, the verdict is a joint function and a head with
    the right inputs could do better than any univariate number suggests.
    """
    n, d = len(rows), len(fields)
    if n == 0 or d == 0:
        return float("nan")
    cols = []
    for f in fields:
        vals = [r.get(f, 0.0) for r in rows]
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / max(1, n - 1)
        sd = math.sqrt(var) or 1.0
        cols.append([(v - mu) / sd for v in vals])
    w, b = [0.0] * d, 0.0
    for _ in range(iters):
        gw, gb = [0.0] * d, 0.0
        for i in range(n):
            z = b + sum(w[j] * cols[j][i] for j in range(d))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            e = p - labels[i]
            gb += e
            for j in range(d):
                gw[j] += e * cols[j][i]
        b -= lr * gb / n
        for j in range(d):
            w[j] -= lr * gw[j] / n
    scores = [b + sum(w[j] * cols[j][i] for j in range(d)) for i in range(n)]
    return auroc(list(zip(scores, labels)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--objects-jsonl", required=True, action="append",
                   help="Path to objects.jsonl. Repeatable to pool sources.")
    p.add_argument("--min-coverage", type=float, default=0.5,
                   help="Skip fields present on fewer than this fraction of rows.")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--max-categories", type=int, default=12,
                   help="Skip string fields with more distinct values than this "
                        "(free text such as judge_reason would otherwise become a "
                        "near-unique id and score spuriously well).")
    p.add_argument("--target-field", default=None,
                   help="Score fields against THIS field as the label, instead of "
                        "stage_reached's accept/reject. Dotted paths index nested "
                        "dicts (e.g. mesh.usable). Lets a CANDIDATE label be tested "
                        "for learnability before any annotation/cache rebuild -- the "
                        "measurement that matters, since a label can be perfectly "
                        "deterministic and still not be a function of anything "
                        "observable before reconstruction (which is exactly what "
                        "stage_reached turned out to be: 0.568 from the pipeline's "
                        "own 8 pre-recon measurements combined).")
    p.add_argument("--target-threshold", type=float, default=None,
                   help="With a CONTINUOUS --target-field, split at this value "
                        "(>= is positive). Omit for a boolean/0-1 field. A "
                        "continuous target with no threshold is split at its median, "
                        "which is reported.")
    args = p.parse_args()

    # Same population build_annotations keeps: judge_accepted as positive,
    # judge_rejected/gated_out_step6 as negative, everything else dropped.
    rows, labels, stages, cat_rows = [], [], [], []
    raw_stages = Counter()
    raw_targets = []            # (flat_row, target_value) when --target-field
    for path in args.objects_jsonl:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                st = r.get("stage_reached")
                raw_stages[st] += 1
                flat = flatten(r)
                if args.target_field:
                    # A candidate label: keep every row that HAS the field,
                    # regardless of stage_reached -- the point is to test a
                    # different target, so the accept/reject population is
                    # not the relevant one.
                    tv = flat.get(args.target_field)
                    if tv is None:
                        continue
                    raw_targets.append((flat, tv, flatten_categorical(r)))
                    continue
                if st == "judge_accepted":
                    y = 1
                elif st in ("judge_rejected", "gated_out_step6"):
                    y = 0
                else:
                    continue
                rows.append(flat)
                cat_rows.append(flatten_categorical(r))
                labels.append(y)
                stages.append(st)

    if args.target_field:
        if not raw_targets:
            raise SystemExit(
                f"No row carried a numeric/boolean field '{args.target_field}'. "
                f"Run without --target-field to list the fields that exist.")
        vals = sorted(t for _, t, _ in raw_targets)
        distinct = len(set(vals))
        if args.target_threshold is not None:
            thr = args.target_threshold
        elif distinct <= 2:
            thr = max(vals)         # boolean/0-1: positive is the larger value
        else:
            thr = vals[len(vals) // 2]
            print(f"--target-field {args.target_field} is continuous "
                  f"({distinct} distinct values); splitting at its median {thr:g}")
        for flat, tv, cat in raw_targets:
            # The target itself must not be scored against itself.
            flat.pop(args.target_field, None)
            cat.pop(args.target_field, None)
            rows.append(flat)
            cat_rows.append(cat)
            labels.append(1 if tv >= thr else 0)
        print(f"target: {args.target_field} >= {thr:g}\n")

    print(f"rows read:        {sum(raw_stages.values())}")
    print(f"{'target' if args.target_field else 'gated'} population: {len(rows)}  "
          f"({sum(labels) / max(1,len(labels)):.1%} positive)")
    print(f"stage mix:        {dict(raw_stages.most_common())}\n")
    if not rows:
        raise SystemExit("No usable rows found for the requested label.")

    # One-hot expand low-cardinality string fields into indicators. A
    # field like is_suitable ("YES"/"NO") or coverage_status carries real
    # signal that the numeric pass cannot see; high-cardinality fields
    # (free text such as judge_reason, or per-object names) are skipped --
    # an indicator per distinct value would be a near-unique id and score
    # spuriously well.
    cat_counts = Counter()
    for cr in cat_rows:
        for k, v in cr.items():
            cat_counts[k] += 1
    n_rows = len(rows)
    expanded = 0
    for field in sorted(cat_counts):
        if cat_counts[field] < args.min_coverage * n_rows:
            continue
        values = Counter(cr[field] for cr in cat_rows if field in cr)
        if len(values) > args.max_categories:
            print(f"  skipping categorical {field}: {len(values)} distinct "
                  f"values (> --max-categories {args.max_categories})")
            continue
        for val, _ in values.most_common():
            col = f"{field}=={val}"
            for r, cr in zip(rows, cat_rows):
                if field in cr:
                    r[col] = 1.0 if cr[field] == val else 0.0
            expanded += 1
    if expanded:
        print(f"expanded {expanded} categorical indicator(s) from string fields\n")

    counts = Counter(k for r in rows for k in r)
    fields = [k for k, c in counts.items() if c >= args.min_coverage * len(rows)]
    print(f"numeric/boolean fields present on >={args.min_coverage:.0%} of rows: "
          f"{len(fields)} (of {len(counts)} total)\n")

    scored = []
    for f in fields:
        pairs = [(r[f], y) for r, y in zip(rows, labels) if f in r]
        a = auroc(pairs)
        if not math.isnan(a):
            # report distance from chance, so an inversely-predictive field
            # ranks by strength rather than being buried below 0.5
            scored.append((max(a, 1.0 - a), a, f, len(pairs)))
    scored.sort(reverse=True)

    print(f"{'|AUROC-.5|+.5':>13}  {'AUROC':>6}  {'n':>6}  field")
    print("-" * 78)
    for strength, a, f, n in scored[:args.top]:
        lo = f.lower()
        tag = ""
        if any(h in lo for h in POST_RECONSTRUCTION_HINTS):
            tag = "  [POST-RECON? may not be available at inference]"
        elif any(h in lo for h in PRE_RECONSTRUCTION_HINTS):
            tag = "  [pre-recon: plausibly computable from video]"
        print(f"{strength:>13.3f}  {a:>6.3f}  {n:>6}  {f}{tag}")

    pre = [f for _, _, f, _ in scored
           if any(h in f.lower() for h in PRE_RECONSTRUCTION_HINTS)
           and not any(h in f.lower() for h in POST_RECONSTRUCTION_HINTS)]
    print()
    print(f"multivariate logistic, ALL {len(fields)} fields:        "
          f"{logistic_auroc(rows, fields, labels):.3f}")
    if pre:
        print(f"multivariate logistic, {len(pre)} PRE-RECON fields only: "
              f"{logistic_auroc(rows, pre, labels):.3f}")
        print("  ^ READ THIS AS A BOUND ON THE LISTED FIELDS, NOT ON VIDEO.")
        print("    It says how much THESE scalars explain. Whether it also")
        print("    bounds a video-only head depends on the label:")
        print()
        print("    (a) Label has NO video-side cause -- e.g. a VLM judging a")
        print("        hallucinated mesh against a text description. Then the")
        print("        pipeline's scalars are a fair stand-in for perfect")
        print("        features, and a low number here is strong evidence to")
        print("        stop. (stage_reached measured 0.568 this way; the head")
        print("        reached 0.679 and plateaued.)")
        print()
        print("    (b) Label IS determined by video content -- e.g. observed")
        print("        surface fraction, set by camera trajectory and object")
        print("        shape. Then a low number means these scalars are")
        print("        impoverished, NOT that the video is. A single scalar")
        print("        like angular_span_deg cannot distinguish a smooth orbit")
        print("        from jitter-and-return, and carries no shape info. A")
        print("        64-frame feature sequence through a 3D-aware aggregator")
        print("        has strictly more information and CAN exceed this.")
        print()
        print("    Decide which case you are in from the label's causal story,")
        print("    not from this number. In case (b) treat it as a FLOOR and")
        print("    measure the real feature path directly -- see")
        print("    probe_aggregator_regression.py.")
    else:
        print("  No field names matched the pre-reconstruction heuristic -- "
              "inspect the field list above and judge availability by hand.")

    print("\nCAVEAT: these are the pipeline's own measurements, computed with full")
    print("access to its intermediate state. A head must infer them from video, so")
    print("the pre-recon number is an UPPER bound, not an achievable target.")


if __name__ == "__main__":
    main()


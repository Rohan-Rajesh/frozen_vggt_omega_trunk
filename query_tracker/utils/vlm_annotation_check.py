"""
VLM-based annotation sanity check: for every (annotation, frame) pair in a
YTVIS-style annotations.json, crops the corresponding frame JPEG around the
mask (padded, mask drawn as a translucent overlay -- see _crop_with_overlay),
sends the crop to a running vLLM OpenAI-compatible server hosting Qwen2.5-VL,
and asks it a single yes/no sanity-check question: does this highlighted
region correspond to one real, distinct physical object (not a wall/floor/
sky/shadow/reflection, and not a region that clearly spans multiple unrelated
objects or is mostly empty/background)?

Every (video_id, ann_id, frame_idx) Qwen flags as bad is appended IMMEDIATELY
to --output-path as one JSON line (not buffered until the run finishes) --
this script only ever WRITES a discard list; it never modifies
annotations.json itself (same staged, diagnose-then-act pattern as
diagnose_multi_component_masks.py -- a separate future script would consume
this file to actually filter a dataset).

Checks EVERY frame of EVERY annotation by default (no sampling) -- for a
large dataset this can mean a very large number of VLM calls; see --frames-
per-annotation to sample instead if a full pass isn't affordable.

RESUMABLE: if --output-path already exists (e.g. a previous run was
interrupted), every (video_id, ann_id, frame_idx) already present in it
(bad OR explicitly marked checked-and-good, see --progress-path) is skipped
on restart rather than re-queried.

REQUIRES a vLLM OpenAI-compatible server already running and reachable at
--vllm-base-url (this script is a pure HTTP client, see module-level
comment "WHY A SEPARATE SERVER PROCESS"). Start it yourself, e.g.:

    vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000

For multi-GPU throughput, prefer running SEVERAL independent single-GPU
server replicas (one process per GPU, e.g. ports 8000/8001/8002/8003) over
one server with --tensor-parallel-size>1 -- vLLM's own docs note tensor
parallelism's cross-GPU communication overhead dominates for many small,
independent requests like these classification calls, and data parallelism
(independent replicas, this script load-balances across them) scales closer
to linearly for this workload. Pass every replica's base URL to
--vllm-base-url (repeatable).

WHY A SEPARATE SERVER PROCESS (not vllm.LLM() in-process)
-----------------------------------------------------------------------
Keeps this script a thin, stateless async HTTP client -- vLLM's own
continuous batching on the server side is what actually achieves high
throughput under many concurrent requests (--max-concurrent-requests below
controls how many in-flight requests THIS script keeps open at once, not
how vLLM batches them internally). Also decouples this script's Python
environment/version from vLLM's, and lets the same running server be reused
by other tooling later.

WHY NOT GUIDED/STRUCTURED JSON OUTPUT
-----------------------------------------------------------------------
vLLM's response_format={"type": "json_schema", ...} (guided decoding) has a
documented, unresolved bug specifically for Qwen2.5-VL as of recent vLLM
releases (schema violations under both the xgrammar and outlines backends --
see vllm-project/vllm#13038) -- this script instead asks for a single fixed-
format line ("GOOD" or "BAD: <reason>") at temperature 0 and parses it
client-side with a strict regex, retrying on a parse failure (see
_parse_verdict) rather than depending on guided decoding at all.

Usage:
    python -m query_tracker.utils.vlm_annotation_check \
        --annotations-path /path/to/train_root/annotations.json \
        --frames-root /path/to/train_root/frames \
        --output-path ./diag_out/bad_annotations.jsonl \
        --vllm-base-url http://localhost:8000/v1 \
        --vllm-base-url http://localhost:8001/v1 \
        [--model Qwen/Qwen2.5-VL-7B-Instruct] \
        [--max-concurrent-requests 64] [--max-crop-side 512] \
        [--base-padding-pixels 2000] [--min-padding-pixels 5] [--max-padding-pixels 150] \
        [--frames-per-annotation -1] [--max-retries 2] [--max-tokens 800]
"""

import argparse
import asyncio
import base64
import io
import json
import os
import re
import time

import numpy as np
from openai import AsyncOpenAI
from PIL import Image, ImageDraw

from query_tracker.ytvis_dataloader import _decode_segmentation

_MASK_COLOR = (255, 45, 85)  # a single fixed highlight color -- only ever one mask per crop, no need for a palette

_PROMPT = (
    "You are checking the quality of an object segmentation annotation used to train a "
    "computer vision model. The image below shows a cropped region of a video frame, with "
    "one specific annotated region highlighted in translucent red.\n\n"
    "Decide whether the highlighted region is a VALID annotation of ONE real, distinct "
    "physical object (e.g. a cup, a chair, a person, a bag -- any single tangible thing).\n\n"
    "Mark it BAD if any of the following is true:\n"
    "- The highlighted region is NOT a distinct physical object (e.g. it's a wall, floor, "
    "ceiling, sky, table surface, shadow, reflection, or empty/background space).\n"
    "- The highlighted region clearly spans parts of two or more UNRELATED objects, not one "
    "coherent object.\n"
    "- The highlighted region is mostly empty/background and does not meaningfully cover a "
    "real object.\n\n"
    "Do NOT explain your reasoning. Do NOT describe the image. Respond with ONLY ONE line, in "
    "exactly one of these two formats, and nothing else before or after it:\n"
    "GOOD\n"
    "BAD: <reason, under 12 words>\n"
)

_VERDICT_RE = re.compile(r"^\s*(GOOD|BAD)\s*:?\s*(.*)$", re.IGNORECASE)


def _padding_pixels(mask_area: float, base_pixels: float, min_padding: float, max_padding: float) -> float:
    """mask_area: pixel count of the mask's foreground. Padding is inversely
    proportional to mask size (base_pixels / sqrt(area)) -- a small mask
    gets a lot of relative padding (so the VLM has enough surrounding
    context to judge a tiny object), a huge mask gets very little extra
    padding (avoids pulling in unrelated surrounding clutter), clamped to
    [min_padding, max_padding] pixels."""
    if mask_area <= 0:
        return max_padding
    raw = base_pixels / (mask_area ** 0.5)
    return max(min_padding, min(max_padding, raw))


def _crop_with_overlay(
    frame_path: str, mask: np.ndarray, base_padding_pixels: float, min_padding_pixels: float,
    max_padding_pixels: float, max_crop_side: int,
) -> Image.Image | None:
    """frame_path: path to the frame JPEG at the mask's own native
    resolution. mask: (H, W) bool. Returns an RGB crop, padded around the
    mask's tight bbox (see _padding_pixels) and clipped to the frame, with
    the mask drawn as a translucent highlight on top -- or None if the mask
    is empty. Resized so its longer side is at most max_crop_side (keeps
    request payload size/latency predictable regardless of source
    resolution)."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    area = float(ys.size)
    pad = _padding_pixels(area, base_padding_pixels, min_padding_pixels, max_padding_pixels)

    height, width = mask.shape
    x1 = max(int(xs.min() - pad), 0)
    y1 = max(int(ys.min() - pad), 0)
    x2 = min(int(xs.max() + 1 + pad), width)
    y2 = min(int(ys.max() + 1 + pad), height)

    with Image.open(frame_path) as img:
        base = img.convert("RGB").convert("RGBA")

    mask_img = Image.fromarray((mask.astype(np.uint8) * 140), mode="L")
    color_layer = Image.new("RGBA", base.size, _MASK_COLOR + (0,))
    color_layer.putalpha(mask_img)
    composited = Image.alpha_composite(base, color_layer).convert("RGB")

    crop = composited.crop((x1, y1, x2, y2))
    longer_side = max(crop.size)
    if longer_side > max_crop_side:
        scale = max_crop_side / longer_side
        new_size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
        crop = crop.resize(new_size, Image.Resampling.BICUBIC)
    return crop


def _image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_verdict(response_text: str) -> tuple[bool, str] | None:
    """Returns (is_bad, reason) parsed from the response, or None if no
    line matches the expected "GOOD" / "BAD: <reason>" format at all
    (caller should retry). reason is "" for a GOOD verdict.

    Scans lines from the LAST non-empty one backward, not just the first
    line of the whole response -- some models (reasoning-style, or ones
    that ignore the prompt's "do not explain" instruction, see _PROMPT)
    think out loud before their final answer regardless of instruction, so
    the actual verdict is often the LAST line, not necessarily the only
    line. The first line found (scanning backward) that matches GOOD/BAD
    wins; a response that never emits either keyword returns None."""
    lines = [line.strip() for line in response_text.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        match = _VERDICT_RE.match(line)
        if match is not None:
            verdict, rest = match.group(1).upper(), match.group(2).strip()
            if verdict == "GOOD":
                return False, ""
            return True, (rest or "no reason given")
    return None


class _ClientPool:
    """Round-robins requests across one or more vLLM server replicas (see
    module docstring, "WHY A SEPARATE SERVER PROCESS" -- data-parallel
    replicas, not a single tensor-parallel server, is the recommended
    multi-GPU setup for this workload)."""

    def __init__(self, base_urls: list[str]):
        self._clients = [AsyncOpenAI(base_url=url, api_key="EMPTY") for url in base_urls]
        self._next = 0

    def get(self) -> AsyncOpenAI:
        client = self._clients[self._next % len(self._clients)]
        self._next += 1
        return client


async def _check_one(
    client: AsyncOpenAI, model: str, crop: Image.Image, max_retries: int, max_tokens: int,
) -> tuple[bool, str, str | None]:
    """Sends one crop to the VLM, parses the verdict. Returns (is_bad,
    reason, raw_text) -- raw_text is the LAST attempt's raw response, only
    non-None when parsing ultimately failed (the caller, _worker, is
    responsible for actually logging it). Falls back to (False, "",
    raw_text) -- i.e. treated as GOOD, not flagged -- if every attempt
    fails to parse, so a run of malformed responses fails OPEN (doesn't
    spuriously flood the output with false "bad" flags from unparseable
    garbage) rather than closed.

    Retries are a FRESH, independent attempt each time (same original
    prompt/max_tokens, no conversation history carried over) -- an earlier
    version tried continuing the failed conversation with a short "stop
    analyzing, answer now" follow-up at a small max_tokens, on the theory
    that this model's self-doubting analysis loops ("wait, let me look
    closer" repeatedly) needed to be interrupted rather than out-waited.
    That approach failed WORSE in practice: the model kept restarting its
    analysis from scratch even after being told to stop, and the small
    retry token budget just truncated it again, sooner, meaning every
    logged "unparseable" case was actually the (further-truncated) RETRY
    output, not the original attempt -- misleading to debug. A plain fresh
    retry at a small nonzero temperature (see _RETRY_TEMPERATURE) is
    simpler and gives each attempt a genuine independent chance, rather
    than compounding an already-struggling response with an even smaller
    budget.
    """
    data_url = _image_to_data_url(crop)
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": _PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    }]

    last_text = ""
    for attempt in range(max_retries + 1):
        # temperature=0 on every attempt risks a real serving stack (vLLM
        # batching/KV-cache effects can make temp=0 not perfectly
        # reproducible run-to-run, but that's not something to rely on) --
        # use a small nonzero temperature on retries specifically, so a
        # retry is a genuinely different roll, not a near-certain repeat of
        # the same failure.
        temperature = 0.0 if attempt == 0 else 0.4
        response = await client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
        )
        last_text = response.choices[0].message.content or ""
        parsed = _parse_verdict(last_text)
        if parsed is not None:
            return parsed[0], parsed[1], None
    return False, "__unparseable_response__", f"[after {max_retries + 1} attempt(s), last was: {last_text!r}]"


async def _worker(
    queue: asyncio.Queue, pool: _ClientPool, model: str, max_retries: int, max_tokens: int,
    output_file, progress_file, stats: dict, stats_lock: asyncio.Lock,
) -> None:
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return
        video_id, ann_id, frame_idx, crop = item
        client = pool.get()
        try:
            is_bad, reason, raw_text = await _check_one(client, model, crop, max_retries, max_tokens)
        except Exception as exc:  # noqa: BLE001 -- log and continue, one bad request shouldn't kill the run
            async with stats_lock:
                stats["errors"] += 1
            print(f"\n  ERROR video_id={video_id} ann_id={ann_id} frame={frame_idx}: {exc}", flush=True)
            queue.task_done()
            continue

        if raw_text is not None:
            async with stats_lock:
                stats["unparseable"] += 1
                should_log = stats["unparseable"] <= 5
            if should_log:
                print(
                    f"\n  UNPARSEABLE response for video_id={video_id} ann_id={ann_id} "
                    f"frame={frame_idx} (after retries) -- raw model output was: {raw_text!r}",
                    flush=True,
                )

        record = {"video_id": video_id, "ann_id": ann_id, "frame_idx": frame_idx}
        if is_bad:
            output_file.write(json.dumps({**record, "reason": reason}) + "\n")
            output_file.flush()
        progress_file.write(json.dumps(record) + "\n")
        progress_file.flush()

        async with stats_lock:
            stats["checked"] += 1
            if is_bad:
                stats["bad"] += 1
            checked = stats["checked"]
        if checked % 50 == 0:
            elapsed = time.monotonic() - stats["start_time"]
            rate = checked / elapsed if elapsed > 0 else 0.0
            print(
                f"\r  checked={checked}/{stats['total']} bad={stats['bad']} "
                f"errors={stats['errors']} unparseable={stats['unparseable']} "
                f"rate={rate:.1f}/s",
                end="", flush=True,
            )
        queue.task_done()


def _load_already_checked(progress_path: str) -> set[tuple[int, int, int]]:
    """Reads --progress-path's JSONL (every checked triple, bad or good --
    see main()) if it already exists from an earlier, interrupted run, and
    returns the set of (video_id, ann_id, frame_idx) triples to SKIP this
    time (see module docstring, "RESUMABLE")."""
    if not os.path.isfile(progress_path):
        return set()
    seen = set()
    with open(progress_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            seen.add((record["video_id"], record["ann_id"], record["frame_idx"]))
    return seen


def _iter_crop_jobs(
    data: dict, frames_root: str, already_checked: set[tuple[int, int, int]], frames_per_annotation: int,
    base_padding_pixels: float, min_padding_pixels: float, max_padding_pixels: float, max_crop_side: int,
):
    """Generator yielding (video_id, ann_id, frame_idx, crop) for every
    frame that needs checking -- skips already_checked triples (resume) and
    frames with no segmentation. frames_per_annotation<0 (default) checks
    every present frame; frames_per_annotation>0 samples that many present
    frames, evenly spaced, per annotation instead."""
    videos_by_id = {v["id"]: v for v in data["videos"]}

    for ann in data["annotations"]:
        video = videos_by_id.get(ann.get("video_id"))
        if video is None:
            continue  # orphaned annotation -- see validate_ytvis.py, not this script's concern
        video_id = ann["video_id"]
        ann_id = ann["id"]
        height, width = video["height"], video["width"]
        frame_path_for = lambda idx: os.path.join(frames_root, video["file_names"][idx])  # noqa: E731

        present_frames = [i for i, seg in enumerate(ann.get("segmentations", [])) if seg not in (None, [])]
        if frames_per_annotation > 0 and len(present_frames) > frames_per_annotation:
            step = len(present_frames) / frames_per_annotation
            present_frames = sorted({present_frames[int(i * step)] for i in range(frames_per_annotation)})

        for frame_idx in present_frames:
            if (video_id, ann_id, frame_idx) in already_checked:
                continue
            frame_path = frame_path_for(frame_idx)
            if not os.path.isfile(frame_path):
                print(f"  WARNING: frame not found at {frame_path}, skipping video_id={video_id} "
                      f"ann_id={ann_id} frame={frame_idx}", flush=True)
                continue
            mask = _decode_segmentation(ann["segmentations"][frame_idx], height, width).astype(bool)
            crop = _crop_with_overlay(
                frame_path, mask, base_padding_pixels, min_padding_pixels, max_padding_pixels, max_crop_side,
            )
            if crop is None:
                continue
            yield video_id, ann_id, frame_idx, crop


def _count_pending_jobs(data: dict, already_checked: set[tuple[int, int, int]], frames_per_annotation: int) -> int:
    """Cheap (no image I/O) count of how many jobs _iter_crop_jobs will
    actually yield, given sampling and already-checked filtering -- used to
    set stats["total"] BEFORE any crops are generated, so the live progress
    line's denominator is correct from the first printed line instead of
    reading 0 until the (potentially very slow, on a large dataset) crop-
    generation pass finishes. Mirrors _iter_crop_jobs' own present-frame/
    sampling logic exactly, but only counts -- doesn't decode/crop
    anything, so this is fast even on tens of thousands of frames."""
    videos_by_id = {v["id"]: v for v in data["videos"]}
    count = 0
    for ann in data["annotations"]:
        video = videos_by_id.get(ann.get("video_id"))
        if video is None:
            continue
        video_id, ann_id = ann["video_id"], ann["id"]
        present_frames = [i for i, seg in enumerate(ann.get("segmentations", [])) if seg not in (None, [])]
        if frames_per_annotation > 0 and len(present_frames) > frames_per_annotation:
            step = len(present_frames) / frames_per_annotation
            present_frames = sorted({present_frames[int(i * step)] for i in range(frames_per_annotation)})
        count += sum(1 for frame_idx in present_frames if (video_id, ann_id, frame_idx) not in already_checked)
    return count


async def _feed_queue(queue: asyncio.Queue, data: dict, args: argparse.Namespace, already_checked: set) -> None:
    """Runs _iter_crop_jobs (blocking image decode/crop/resize work, see
    that function's docstring) in a background thread via
    loop.run_in_executor, so the crop-GENERATION pass overlaps with the
    WORKERS already consuming from the queue and sending requests, instead
    of one big synchronous pass fully populating the queue before any
    worker can start (the earlier bug: on a large dataset, that made
    stats["total"] read 0 -- and workers idle -- for the entire, potentially
    very slow, crop-generation duration)."""
    loop = asyncio.get_running_loop()
    job_iter = _iter_crop_jobs(
        data, args.frames_root, already_checked, args.frames_per_annotation,
        args.base_padding_pixels, args.min_padding_pixels, args.max_padding_pixels, args.max_crop_side,
    )
    while True:
        job = await loop.run_in_executor(None, lambda: next(job_iter, None))
        if job is None:
            break
        await queue.put(job)


async def _run(args: argparse.Namespace) -> None:
    print(f"Loading {args.annotations_path} ...")
    with open(args.annotations_path) as f:
        data = json.load(f)

    already_checked = _load_already_checked(args.progress_path)
    if already_checked:
        print(f"Resuming: {len(already_checked)} (video, ann, frame) triple(s) already checked, skipping them.")

    total_present = sum(
        len([s for s in ann.get("segmentations", []) if s not in (None, [])])
        for ann in data["annotations"]
    )
    print(f"{len(data['annotations'])} annotation(s), {total_present} present frame-instance(s) total "
          f"(before sampling/resume filtering).")

    pending = _count_pending_jobs(data, already_checked, args.frames_per_annotation)
    print(f"{pending} job(s) to check this run (after sampling/resume filtering).")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)) or ".", exist_ok=True)
    output_file = open(args.output_path, "a")
    progress_file = open(args.progress_path, "a")

    pool = _ClientPool(args.vllm_base_url)
    stats = {"checked": 0, "bad": 0, "errors": 0, "unparseable": 0, "total": pending, "start_time": time.monotonic()}
    stats_lock = asyncio.Lock()

    queue: asyncio.Queue = asyncio.Queue(maxsize=args.max_concurrent_requests * 4)
    workers = [
        asyncio.create_task(_worker(queue, pool, args.model, args.max_retries, args.max_tokens, output_file, progress_file, stats, stats_lock))
        for _ in range(args.max_concurrent_requests)
    ]

    print(f"\nChecking with {len(args.vllm_base_url)} server replica(s) and "
          f"{args.max_concurrent_requests} concurrent request(s)...")
    await _feed_queue(queue, data, args, already_checked)

    for _ in workers:
        await queue.put(None)
    await queue.join()
    for worker in workers:
        await worker

    output_file.close()
    progress_file.close()

    elapsed = time.monotonic() - stats["start_time"]
    print(
        f"\n\nDone. checked={stats['checked']} bad={stats['bad']} errors={stats['errors']} "
        f"unparseable={stats['unparseable']} in {elapsed:.1f}s ({stats['checked'] / max(elapsed, 1e-6):.2f}/s)."
    )
    print(f"Bad annotations written to {args.output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a YTVIS-style annotations.json.")
    parser.add_argument(
        "--frames-root", required=True,
        help="Directory that video[\"file_names\"] entries are relative to.",
    )
    parser.add_argument(
        "--output-path", default="./diag_out/bad_annotations.jsonl",
        help="Appended to incrementally as bad verdicts come in -- one JSON line per bad "
             "(video_id, ann_id, frame_idx, reason).",
    )
    parser.add_argument(
        "--progress-path", default=None,
        help="Appended to incrementally with EVERY checked (video_id, ann_id, frame_idx) -- bad "
             "or good -- used to skip already-checked triples on a resumed run (see module "
             "docstring, RESUMABLE). Defaults to --output-path with a .progress.jsonl suffix.",
    )
    parser.add_argument(
        "--vllm-base-url", action="append", required=True,
        help="Base URL of a running vLLM OpenAI-compatible server (e.g. http://localhost:8000/v1). "
             "Repeatable -- pass once per server replica for multi-GPU throughput (see module "
             "docstring for why independent replicas are recommended over --tensor-parallel-size).",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Model name as registered with the vLLM server(s).")
    parser.add_argument(
        "--max-concurrent-requests", type=int, default=64,
        help="Number of concurrent in-flight requests THIS script keeps open across all server "
             "replicas combined (64 default) -- vLLM's own continuous batching handles the actual "
             "GPU-side batching; this just controls client-side concurrency/queue depth.",
    )
    parser.add_argument(
        "--max-crop-side", type=int, default=512,
        help="Crops are resized so their longer side is at most this many pixels (512 default) "
             "before being sent to the VLM -- keeps payload size/latency predictable.",
    )
    parser.add_argument(
        "--base-padding-pixels", type=float, default=2000.0,
        help="Numerator of the padding formula: padding_px = base_padding_pixels / sqrt(mask_area) "
             "(clamped to [--min-padding-pixels, --max-padding-pixels]). Higher = more padding "
             "overall.",
    )
    parser.add_argument("--min-padding-pixels", type=float, default=5.0)
    parser.add_argument("--max-padding-pixels", type=float, default=150.0)
    parser.add_argument(
        "--frames-per-annotation", type=int, default=-1,
        help="Check every present frame of every annotation by default (-1). Set to a positive "
             "integer to instead sample that many evenly-spaced present frames per annotation "
             "(much cheaper on a large dataset, at the cost of possibly missing a per-frame-only "
             "issue).",
    )
    parser.add_argument(
        "--max-retries", type=int, default=2,
        help="Retries for a response that doesn't parse as GOOD/BAD: <reason> (2 default) before "
             "falling back to treating it as GOOD (fails open -- see _check_one's docstring).",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=800,
        help="Max output tokens per request (800 default). Needs real headroom -- some models "
             "reason step-by-step before reaching a verdict regardless of the prompt's 'do not "
             "explain' instruction, and some (confirmed in practice with a real model on this "
             "task) loop through extensive self-doubting analysis ('wait, let me look closer') "
             "on ambiguous crops even across independent retries -- too small a value truncates "
             "the response before the GOOD/BAD line is ever generated (100%% unparseable at the "
             "old max_tokens=64; still a meaningful fraction unparseable even at 400 for a model "
             "with this behavior). Lower this once you've confirmed your model reliably answers "
             "tersely, to save latency/cost -- a compliant model only needs a few tokens.",
    )
    args = parser.parse_args()
    if args.progress_path is None:
        base, _ext = os.path.splitext(args.output_path)
        args.progress_path = f"{base}.progress.jsonl"

    asyncio.run(_run(args))


if __name__ == "__main__":
    main()


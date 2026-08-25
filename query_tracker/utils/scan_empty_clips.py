
"""
One-time diagnostic: how often does a real training clip (a num_frames-
window sampled the SAME way ytvis_dataloader.YTVISDataset.__getitem__
does, via sample_frame_indices) end up with ZERO visible GT tracks across
every frame in the window?

Motivation: "[diag] matcher quality (last local video): no GT tracks in
this clip" was observed repeatedly in a real SA-V training run's logs at
iteration ~42700/60000, alongside a durable rolling-IoU plateau (~0.20-0.23)
that isn't explained by annotation correctness (visually confirmed good),
object size (checked via sav_size_stats.py -- NOT skewed small), or query
collapse (shared/per_query ratio is healthy, 0.6x, at this same iteration).
A meaningful fraction of empty-GT training clips would directly reduce
real learning signal per step without any of those being broken --
SA-V's manual masklets can have a nonzero masklet_first_appeared_frame
(object appears partway through) and objects can have long absent
stretches, so a window landing entirely within such a gap has nothing to
supervise mask/matcher learning on.

Usage (edit ANNOTATIONS_PATH below, or pass as sys.argv[1]):
    python scan_empty_clips.py /path/to/annotations.json
"""

import json
import random
import sys

sys.path.insert(0, "/Users/rohan/Developer/Projects/Current/AI2/frozen_vggt_omega_trunk")
from query_tracker.ytvis_dataloader import sample_frame_indices  # noqa: E402

NUM_FRAMES = 5  # CONFIG.data.num_frames, see config.json
NUM_TRIALS_PER_VIDEO = 20  # simulate this many random window draws per video (is_train=True samples a random start)
SEED = 0


def main() -> None:
    annotations_path = sys.argv[1] if len(sys.argv) > 1 else "annotations.json"
    print(f"Loading {annotations_path} ...")
    with open(annotations_path) as f:
        data = json.load(f)

    anns_by_video_id: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        anns_by_video_id.setdefault(ann["video_id"], []).append(ann)

    rng = random.Random(SEED)

    # --- Stat 1: whole-video presence -- does each video have AT LEAST ONE
    # frame, anywhere, with a non-empty GT track? (a video failing this is
    # a data problem regardless of windowing) ---
    videos_with_no_gt_anywhere = 0

    # --- Stat 2: simulated real training-clip emptiness -- draw
    # NUM_TRIALS_PER_VIDEO random num_frames-windows per video (matching
    # is_train=True's random-start sampling) and check whether ANY frame in
    # the window has ANY non-empty track across ALL the video's annotations
    # -- this is what "no GT tracks in this clip" in the training logs
    # actually measures. ---
    total_windows = 0
    empty_windows = 0

    for video in data["videos"]:
        video_id = video["id"]
        length = video["length"]
        annos = anns_by_video_id.get(video_id, [])

        non_empty_frame_set = set()
        for ann in annos:
            segs = ann["segmentations"]
            for t, s in enumerate(segs):
                if s not in (None, []):
                    non_empty_frame_set.add(t)

        if not non_empty_frame_set:
            videos_with_no_gt_anywhere += 1

        for _ in range(NUM_TRIALS_PER_VIDEO):
            idxs = sample_frame_indices(length, NUM_FRAMES, is_train=True)
            total_windows += 1
            if not any(t in non_empty_frame_set for t in idxs):
                empty_windows += 1

    num_videos = len(data["videos"])
    print(f"\nScanned {num_videos} video(s), {total_windows} simulated training window(s) "
          f"({NUM_TRIALS_PER_VIDEO} random draws/video, num_frames={NUM_FRAMES})\n")

    print("=== Stat 1: videos with ZERO non-empty GT frames anywhere ===")
    pct = 100 * videos_with_no_gt_anywhere / num_videos if num_videos else 0.0
    print(f"  {videos_with_no_gt_anywhere}/{num_videos} ({pct:.1f}%) -- a nonzero count here is a "
          f"real data problem independent of windowing.")

    print("\n=== Stat 2: simulated real training clips with ZERO visible GT tracks ===")
    pct = 100 * empty_windows / total_windows if total_windows else 0.0
    print(f"  {empty_windows}/{total_windows} ({pct:.1f}%) of sampled {NUM_FRAMES}-frame windows "
          f"had no non-empty track in ANY frame.")
    print(
        "\nA high percentage here directly corroborates \"no GT tracks in this clip\" showing up "
        "repeatedly in training logs -- it means a meaningful fraction of real optimizer steps "
        "get zero mask/matcher learning signal, which would slow convergence without anything "
        "being broken in annotation correctness, object size, or query health."
    )


if __name__ == "__main__":
    main()


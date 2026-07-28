import torch
from pathlib import Path

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens

def _load_aggregator_weights(aggregator: Aggregator, checkpoint_path: str) -> None:
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    prefix = "aggregator."
    aggregator_state = {
        key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)
    }
    if not aggregator_state:
        raise ValueError(
            f"No keys with prefix '{prefix}' found in {checkpoint_path}; "
            "is this a full VGGT-Omega checkpoint?"
        )
    aggregator.load_state_dict(aggregator_state, strict=True)
    print(f"Loaded aggregator weights from {checkpoint_path} "
          f"({len(aggregator_state)} tensors)")

def main(frames_dir: str):
    ckpt_path = "weights/vggt_omega_1b_512.pt"

    image_names = sorted(
        str(p) for p in Path(frames_dir).iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not image_names:
        raise RuntimeError(f"No image files found in {frames_dir}")
    print(f"Found {len(image_names)} frames in {frames_dir}")

    images = load_and_preprocess_images(image_names, image_resolution=256, patch_size=16
    ).to("cuda")
    images = images.unsqueeze(0) # (1, N (no frames), 3, H, W)

    aggregator = Aggregator(patch_size=16, embed_dim=1024).to("cuda").eval()
    _load_aggregator_weights(aggregator, ckpt_path)

    res = frames_to_patch_tokens(aggregator, images)

    print(res)
    return res

if __name__ == "__main__":
    main("/gscratch/krishna/rohanr12/videomt_data/aea/valid/frames/ark_42444768_clip1")
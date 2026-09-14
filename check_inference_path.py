#!/usr/bin/env python3
"""Sanity check 2: does the inference path reproduce the training conditions?

The OpenVLA repository recommends this before blaming the data. Feed the policy
server the frames it was fine-tuned on -- not the robot -- and compare what
comes back against the training labels. If the numbers match the training log,
the inference path is faithful and the problem lies in the data. If they do
not, something between the camera and the model differs from what training saw,
and no amount of data work will fix it.

Two things are compared.

  preprocessing  The server returns the image it actually fed the model
                 (openvla_rgb_base64). The training NPZ stores the image the
                 fine-tune actually saw. Sending the raw capture frame should
                 make those two identical. Any difference is a crop, resize,
                 or colour-space mismatch.

  action         The server's predicted action against the NPZ label, as mean
                 absolute error. The fine-tune reported l1_loss 0.00798, so a
                 faithful path should land near that. An order of magnitude
                 worse points at the preprocessing, the unnorm key, or the
                 gripper convention rather than at the demonstrations.

Run from anywhere with network access to the policy server.

    python3 check_inference_path.py \
      --episode /home/user/isaac_libero/runs/gen/task_00/episode_000 \
      --npz /home/user/isaac_libero/runs/ft_scripted/task_00/rollout_episode_000.npz \
      --server http://10.115.10.87:8000
"""

import argparse
import base64
import io
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


def raw_frames(video: Path, limit: int) -> list[Image.Image]:
    """Decode the capture video the dataset builder read."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video), f"{tmp}/f%05d.png"],
            check=True,
        )
        files = sorted(Path(tmp).glob("f*.png"))[:limit]
        return [Image.open(f).convert("RGB").copy() for f in files]


def predict(server: str, image: Image.Image, instruction: str) -> tuple[np.ndarray, Image.Image]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    body = json.dumps(
        {
            "instruction": instruction,
            "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{server.rstrip('/')}/predict",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    action = np.asarray(payload["action"], dtype=np.float64)
    processed = Image.open(
        io.BytesIO(base64.b64decode(payload["openvla_rgb_base64"]))
    ).convert("RGB")
    return action, processed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True,
                        help="capture directory containing raw_rgb.mp4")
    parser.add_argument("--npz", type=Path, required=True,
                        help="the training NPZ built from that episode")
    parser.add_argument("--server", default="http://10.115.10.87:8000")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--training-l1", type=float, default=0.00798,
                        help="l1_loss reported by the fine-tune, for reference")
    args = parser.parse_args()

    with np.load(args.npz, allow_pickle=True) as data:
        images = np.asarray(data["image"])
        actions = np.asarray(data["action"], dtype=np.float64)
        instruction = str(data["instruction"])

    print(f"instruction : {instruction}")
    print(f"NPZ         : {len(images)} frames, image {images.shape[1:]} ")

    frames = raw_frames(args.episode / "raw_rgb.mp4", len(images) + 4)
    print(f"video       : {len(frames)} frames, raw {frames[0].size}")
    if not frames:
        print("no frames decoded")
        return 1

    n = min(len(frames), len(images), len(actions))
    indices = np.linspace(0, n - 1, min(args.samples, n)).astype(int)

    pixel_errors, action_errors, gripper_hits, offsets = [], [], [], []
    print()
    print("  idx   pixel MAE   action MAE   grip(pred/true)   best-match offset")
    for index in indices:
        predicted, processed = predict(args.server, frames[index], instruction)

        served = np.asarray(processed.resize(
            (images.shape[2], images.shape[1]), Image.BILINEAR), dtype=np.float64)
        trained = images[index].astype(np.float64)
        pixel_mae = float(np.abs(served - trained).mean())

        # If the two are offset by a frame, the true label sits next door.
        window = range(max(0, index - 3), min(len(images), index + 4))
        diffs = {
            k: float(np.abs(
                served - images[k].astype(np.float64)).mean()) for k in window
        }
        best = min(diffs, key=diffs.get)

        action_mae = float(np.abs(predicted[:6] - actions[index][:6]).mean())
        grip_pred = 1 if predicted[6] > 0.5 else 0
        grip_true = 1 if actions[index][6] > 0.5 else 0

        pixel_errors.append(pixel_mae)
        action_errors.append(action_mae)
        gripper_hits.append(grip_pred == grip_true)
        offsets.append(best - index)
        print(f"  {index:3d}   {pixel_mae:9.2f}   {action_mae:10.5f}   "
              f"{grip_pred}/{grip_true}               {best - index:+d}")

    print()
    print(f"pixel MAE        {np.mean(pixel_errors):8.2f}   "
          f"(0 = server reproduces the training image exactly)")
    print(f"action MAE       {np.mean(action_errors):8.5f}   "
          f"(fine-tune reported l1 {args.training_l1})")
    print(f"gripper match    {100 * np.mean(gripper_hits):8.0f}%")
    print(f"frame offset     {np.median(offsets):+8.0f}   "
          f"(non-zero means the dataset builder and the video disagree)")
    print()

    if np.mean(pixel_errors) > 8:
        print("=> preprocessing differs. The model is not seeing what it "
              "trained on; fix this before touching the data.")
    elif np.mean(action_errors) > 5 * args.training_l1:
        print("=> preprocessing matches but predictions do not. Check the "
              "unnorm key and the gripper convention.")
    else:
        print("=> inference path is faithful. The failure is in the data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

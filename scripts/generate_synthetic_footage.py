"""Generate composited scenario fixtures; these do not establish field accuracy."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np


def extract_person_sprite(image_path=None) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a human figure sprite from the canonical benchmark asset."""
    if image_path:
        asset_path = Path(image_path)
    else:
        spec = importlib.util.find_spec("ultralytics")
        if spec is None:
            raise FileNotFoundError("Supply --person-image containing a cropped person; Ultralytics assets are unavailable")
        asset_path = Path(spec.origin).parent / "assets/zidane.jpg"
    if not asset_path.exists():
        raise FileNotFoundError(f"Person asset missing: {asset_path}. Supply --person-image explicitly.")

    img = cv2.imread(str(asset_path))
    # Extract right person (Zidane): bbox roughly [x: 140 to 710, y: 170 to 720]
    # For a clean normalized sprite:
    if img is None:
        raise ValueError(f"Cannot decode person asset: {asset_path}")
    crop = img if image_path else img[180:715, 140:480]
    h, w = crop.shape[:2]
    # Create soft edge mask
    mask = np.ones((h, w), dtype=np.uint8) * 255
    cv2.rectangle(mask, (0, 0), (w, h), 255, -1)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    return crop, mask


def overlay_sprite(
    background: np.ndarray,
    sprite: np.ndarray,
    x: int,
    y: int,
    target_height: int = 140,
    brightness_factor: float = 1.0,
) -> None:
    """Overlays the sprite onto background canvas at (x, y) with target height."""
    bg_h, bg_w = background.shape[:2]
    sh, sw = sprite.shape[:2]
    aspect = sw / float(sh)
    target_width = int(target_height * aspect)

    resized_sprite = cv2.resize(sprite, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    if abs(brightness_factor - 1.0) > 0.02:
        resized_sprite = np.clip(resized_sprite.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)

    # Top-left coordinate
    x1 = x - target_width // 2
    y1 = y - target_height // 2
    x2 = x1 + target_width
    y2 = y1 + target_height

    # Clip to background bounds
    bx1 = max(0, x1)
    by1 = max(0, y1)
    bx2 = min(bg_w, x2)
    by2 = min(bg_h, y2)

    sx1 = bx1 - x1
    sy1 = by1 - y1
    sx2 = sx1 + (bx2 - bx1)
    sy2 = sy1 + (by2 - by1)

    if bx2 > bx1 and by2 > by1:
        # Subtle alpha blending on outer 4 pixels
        crop_sprite = resized_sprite[sy1:sy2, sx1:sx2]
        background[by1:by2, bx1:bx2] = crop_sprite


def create_base_courtyard(width: int, height: int, foliage_sway: float = 0.0) -> np.ndarray:
    """Renders a standard perimeter background."""
    img = np.full((height, width, 3), 115, dtype=np.uint8)
    # Ground plane
    cv2.rectangle(img, (0, int(height * 0.35)), (width, height), (75, 80, 85), -1)
    # Wall
    cv2.rectangle(img, (0, int(height * 0.18)), (width, int(height * 0.35)), (130, 130, 140), -1)
    # Sky
    cv2.rectangle(img, (0, 0), (width, int(height * 0.18)), (170, 175, 185), -1)
    # Fence line
    cv2.line(img, (0, int(height * 0.35)), (width, int(height * 0.35)), (40, 40, 45), 2)

    # Foliage tree in top-right
    tx = int(width * 0.85 + foliage_sway)
    ty = int(height * 0.22)
    cv2.circle(img, (tx, ty), 45, (35, 95, 40), -1)
    cv2.circle(img, (tx + 20, ty - 10), 35, (40, 110, 45), -1)
    return img


def generate_scenario_video(
    scenario_name: str,
    output_path: Path,
    sprite: np.ndarray,
    fps: int = 25,
    duration_sec: float = 5.0,
    width: int = 640,
    height: int = 480,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    total_frames = int(duration_sec * fps)

    for f_idx in range(total_frames):
        t = f_idx / float(fps)
        sway = np.sin(t * 3.0) * 12.0 if "wind" in scenario_name or "foliage" in scenario_name else 0.0
        frame = create_base_courtyard(width, height, foliage_sway=sway)

        if scenario_name == "walking_person":
            # Person walks across screen into secure perimeter zone
            px = int(80 + (t / duration_sec) * 480)
            py = int(height * 0.60)
            overlay_sprite(frame, sprite, px, py, target_height=180)

        elif scenario_name == "stationary_person":
            # Person stands stationary inside zone
            px = int(width * 0.5)
            py = int(height * 0.60)
            overlay_sprite(frame, sprite, px, py, target_height=180)

        elif scenario_name == "distant_person":
            # Distant person walking near horizon
            px = int(120 + (t / duration_sec) * 400)
            py = int(height * 0.42)
            overlay_sprite(frame, sprite, px, py, target_height=90)

        elif scenario_name == "multiple_people":
            # Person 1
            p1x = int(100 + (t / duration_sec) * 440)
            p1y = int(height * 0.55)
            overlay_sprite(frame, sprite, p1x, p1y, target_height=160)

            # Person 2
            p2x = int(540 - (t / duration_sec) * 440)
            p2y = int(height * 0.70)
            overlay_sprite(frame, sprite, p2x, p2y, target_height=190)

        elif scenario_name == "wind_blown_trees":
            # Hard negative: high sway, no person
            pass

        elif scenario_name == "shadows_and_lighting":
            # Hard negative: lighting shifts, no person
            illum = 1.0 + 0.3 * np.sin(t * 2.0)
            shadow_x = int((t / duration_sec) * width * 1.5 - width * 0.2)
            cv2.rectangle(frame, (shadow_x, 0), (shadow_x + 180, height), (50, 50, 50), -1)
            frame = np.clip(frame.astype(np.float32) * illum, 0, 255).astype(np.uint8)

        elif scenario_name == "night_scene":
            # Low light scene
            px = int(100 + (t / duration_sec) * 440)
            py = int(height * 0.60)
            overlay_sprite(frame, sprite, px, py, target_height=180, brightness_factor=0.35)
            frame = np.clip(frame.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)

        writer.write(frame)

    writer.release()
    print(f"Generated test scenario '{scenario_name}': {output_path} ({total_frames} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic test video scenarios.")
    parser.add_argument("--outdir", default="data/test_footage", help="Output directory")
    parser.add_argument("--person-image", help="Local image of a cropped person (optional if packaged asset exists)")
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    sprite, _ = extract_person_sprite(args.person_image)

    scenarios = [
        "walking_person",
        "stationary_person",
        "distant_person",
        "multiple_people",
        "wind_blown_trees",
        "shadows_and_lighting",
        "night_scene",
    ]

    print(f"Generating {len(scenarios)} composited scenario fixtures in {out_dir}...")
    for sc in scenarios:
        video_file = out_dir / f"{sc}.mp4"
        generate_scenario_video(sc, video_file, sprite=sprite)

    print("Scenario fixtures generated. Evaluate with independently labelled real footage before field acceptance.")


if __name__ == "__main__":
    main()

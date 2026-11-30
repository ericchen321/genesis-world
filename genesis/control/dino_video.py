"""Encode the persisted Genesis dino frames and make a keyframe contact sheet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


PHASES = (
    (30, "Initial ground pose"),
    (90, "Approach neck & tail"),
    (120, "Close grippers"),
    (135, "Secure grip"),
    (195, "Lift"),
    (225, "Suspended hold"),
    (285, "Compress"),
    (315, "Compressed hold"),
    (345, "Recover"),
    (405, "Stretch"),
    (435, "Stretched hold"),
    (450, "Relax"),
)
KEYFRAMES = (0, 119, 194, 284, 404, 449)


def phase_name(step: int, run: dict) -> str:
    phases = (
        ((phase["end_step"], phase["label"]) for phase in run["phases"])
        if "phases" in run else PHASES
    )
    return next(label for end, label in phases if step < end)


def annotated_frame(path: Path, step: int, run: dict, fonts: tuple) -> Image.Image:
    with Image.open(path) as source:
        frame = ImageOps.pad(source.convert("RGB"), (1280, 720), color="#151b23")
    overlay = Image.new("RGBA", frame.size)
    draw = ImageDraw.Draw(overlay)
    title_font, phase_font, small_font = fonts
    draw.rounded_rectangle((22, 20, 469, 62), radius=7, fill=(14, 23, 33, 180))
    draw.text((36, 31), "DINO | BIMANUAL DEFORMATION", font=title_font, fill="#edf3f7")
    if run.get("contact_mechanism") == "native_contact_plus_local_snap":
        label = "snap-assisted grasp"
        width = draw.textlength(label, font=small_font)
        left = 1258 - width - 24
        draw.rounded_rectangle((left, 20, 1258, 56), radius=7, fill=(14, 23, 33, 170))
        draw.text((left + 12, 29), label, font=small_font, fill="#d3dce5")
    draw.rounded_rectangle((22, 650, 1258, 702), radius=7, fill=(14, 23, 33, 185))
    draw.text((37, 662), phase_name(step, run), font=phase_font, fill="#edf3f7")
    time_label = f"{(step + 1) / run['control_freq']:05.2f} s"
    width = draw.textlength(time_label, font=phase_font)
    draw.text((1242 - width, 662), time_label, font=phase_font, fill="#edf3f7")
    progress = (step + 1) / run["horizon"]
    draw.line((37, 695, 1242, 695), fill=(191, 214, 228, 65), width=2)
    draw.line((37, 695, 37 + 1205 * progress, 695), fill="#79c7c1", width=2)
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def encode_run(root: Path) -> dict:
    run = json.loads((root / "run.json").read_text())
    fps = run.get("video_fps", run["control_freq"])
    keyframes = run.get("video_keyframes", KEYFRAMES)
    fonts = tuple(ImageFont.truetype("DejaVuSans.ttf", size) for size in (22, 24, 17))
    videos = {}
    sheet_tiles = []
    for camera in run["camera_names"]:
        paths = []
        for step in range(run["horizon"]):
            path = root / "frames" / camera / f"{step:06d}.png"
            if not path.is_file():
                break
            paths.append(path)
        if not paths:
            continue
        output = root / f"{camera}.mp4"
        with imageio.get_writer(
            output, fps=fps, codec="libx264", macro_block_size=None,
            ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4"],
        ) as writer:
            for step, path in enumerate(paths):
                writer.append_data(np.asarray(annotated_frame(path, step, run, fonts)))
        videos[camera] = {
            "path": str(output), "frame_count": len(paths), "fps": fps,
            "duration_s": len(paths) / fps,
        }
        for step in dict.fromkeys(min(index, len(paths) - 1) for index in keyframes):
            tile = annotated_frame(paths[step], step, run, fonts).resize((640, 360), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(tile)
            draw.rectangle((12, 37, 164, 63), fill="#14202b")
            draw.text((18, 40), f"{camera} / {step:03d}", font=fonts[2], fill="#edf3f7")
            sheet_tiles.append(tile)
    if sheet_tiles:
        columns = min(3, len(sheet_tiles))
        rows = (len(sheet_tiles) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * 640, rows * 360), "#151b23")
        for index, tile in enumerate(sheet_tiles):
            sheet.paste(tile, ((index % columns) * 640, (index // columns) * 360))
        sheet.save(root / "summary.png")
    return videos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Run directory, e.g. outputs/dino_bimanual")
    args = parser.parse_args()
    print(json.dumps(encode_run(args.run), indent=2))


if __name__ == "__main__":
    main()

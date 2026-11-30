"""Run a rigid–FEM manipulation task and encode its Genesis camera frames."""

import argparse
import json
from pathlib import Path

from genesis.control.clawhauser_ring_on_stick import (
    PREVIEW_STEPS,
    encode_ring_run,
    run_ring_on_stick_experiment,
)
from genesis.control.dino_bimanual import run_demo
from genesis.control.dino_video import encode_run


CONFIGS = {
    "clawhauser": "control_clawhauser_ring_on_stick.yaml",
    "dino": "control_dino_bimanual_twist_large.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(CONFIGS))
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("scene", "rollout"):
        command = modes.add_parser(mode)
        command.add_argument("--assets-dir", type=Path, required=True, help="HAG4R-MPC assets directory")
        command.add_argument("--config", type=Path)
        command.add_argument("--output", type=Path, required=True, help="New output directory")
        command.add_argument("--precision", choices=("32", "64"), default="64")
        if mode == "scene":
            command.add_argument("--preview", choices=tuple(PREVIEW_STEPS), default="initial")
            command.add_argument("--preview-step", type=int, default=0)
        else:
            command.add_argument("--max-steps", type=int)
            command.add_argument("--no-rgb", action="store_true", help="Skip Genesis camera frames")
    modes.add_parser("encode").add_argument("--run", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "encode":
        videos = encode_ring_run(args.run) if args.task == "clawhauser" else encode_run(args.run)
        summary = {name: {key: value for key, value in video.items() if key != "frame_steps"}
                   for name, video in videos.items()}
        print(json.dumps(summary, indent=2))
        return

    config = args.config or Path(__file__).with_name(CONFIGS[args.task])
    options = {
        "assets_dir": args.assets_dir,
        "precision": args.precision,
        "mode": args.mode,
        "max_steps": args.max_steps if args.mode == "rollout" else None,
        "rgb": args.mode == "scene" or not args.no_rgb,
    }
    if args.task == "clawhauser":
        preview = args.preview if args.mode == "scene" else "initial"
        run_ring_on_stick_experiment(config, args.output, preview=preview, **options)
    else:
        preview_step = args.preview_step if args.mode == "scene" else 0
        run_demo(config, args.output, preview_step=preview_step, **options)


if __name__ == "__main__":
    main()

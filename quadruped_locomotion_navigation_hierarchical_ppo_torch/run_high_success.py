from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def build_cli_args(stage_cfg: dict, save_dir: str, init_manager: str = "", init_worker: str = "") -> list[str]:
    args = [
        "--save_dir",
        save_dir,
    ]

    for k, v in stage_cfg.items():
        key = f"--{k}"
        if isinstance(v, bool):
            if k == "use_curriculum":
                args.append("--use_curriculum" if v else "--no_curriculum")
            elif v:
                args.append(key)
        else:
            args.extend([key, str(v)])

    if init_manager:
        args.extend(["--init_manager_model", init_manager])
    if init_worker:
        args.extend(["--init_worker_model", init_worker])

    return args


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage high-success launcher for hierarchical PPO quadruped project")
    parser.add_argument("--preset", type=str, default="presets/high_success.json")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--output_root", type=str, default="outputs_high_success")
    parser.add_argument("--device", type=str, default="", choices=["", "auto", "cuda", "mps", "cpu"])
    parser.add_argument("--skip_stage1", action="store_true")
    parser.add_argument("--skip_stage2", action="store_true")
    parser.add_argument("--stage1_steps_override", type=int, default=0, help="Optional override for stage-1 total_steps")
    parser.add_argument("--stage2_steps_override", type=int, default=0, help="Optional override for stage-2 total_steps")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    preset_path = (root / args.preset).resolve() if not os.path.isabs(args.preset) else Path(args.preset)
    with open(preset_path, "r", encoding="utf-8") as f:
        preset = json.load(f)

    stage1_cfg = dict(preset["easy_stage"])
    stage2_cfg = dict(preset["hard_finetune_stage"])

    if args.device:
        stage1_cfg["device"] = args.device
        stage2_cfg["device"] = args.device
    if args.stage1_steps_override > 0:
        stage1_cfg["total_steps"] = args.stage1_steps_override
    if args.stage2_steps_override > 0:
        stage2_cfg["total_steps"] = args.stage2_steps_override

    train_py = str((root / "train.py").resolve())
    stage1_dir = str((root / args.output_root / "stage1_easy").resolve())
    stage2_dir = str((root / args.output_root / "stage2_hard_finetune").resolve())

    stage1_ckpt_dir = Path(stage1_dir) / "quadruped_hier_ppo"
    stage1_manager_best = (stage1_ckpt_dir / "best_manager.pt").resolve()
    stage1_worker_best = (stage1_ckpt_dir / "best_worker.pt").resolve()
    stage1_manager_final = (stage1_ckpt_dir / "final_manager.pt").resolve()
    stage1_worker_final = (stage1_ckpt_dir / "final_worker.pt").resolve()

    if not args.skip_stage1:
        cmd1 = [args.python, train_py] + build_cli_args(stage1_cfg, save_dir=stage1_dir)
        run_cmd(cmd1)

    if not args.skip_stage2:
        init_manager = stage1_manager_best if stage1_manager_best.exists() else stage1_manager_final
        init_worker = stage1_worker_best if stage1_worker_best.exists() else stage1_worker_final
        if not (init_manager.exists() and init_worker.exists()):
            raise FileNotFoundError(f"Stage-1 checkpoints not found in {stage1_ckpt_dir}")

        cmd2 = [args.python, train_py] + build_cli_args(
            stage2_cfg,
            save_dir=stage2_dir,
            init_manager=str(init_manager),
            init_worker=str(init_worker),
        )
        run_cmd(cmd2)

    print("High-success run complete.")
    print(f"Stage-1 outputs: {stage1_dir}")
    print(f"Stage-2 outputs: {stage2_dir}")


if __name__ == "__main__":
    main()

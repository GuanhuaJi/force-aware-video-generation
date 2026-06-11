#!/usr/bin/env python3
"""Run pipeline.py across multiple capture folders in parallel.

Each folder is assigned its own GPU (via the `GPU` env var that
pipeline.py honors). The shared HTTP servers (molmopoint, sam2,
sam-audio) serialize their requests on their own, so concurrent runs
don't crash on the server side; the parallelism that this script buys
is on the per-folder GPU subprocesses (TAPIP3D, calibrate, contact,
transform, open_close, loudness).

Example:
    python batch_pipeline.py \\
        --folders /path/cap1 /path/cap2 /path/cap3 \\
        --gpus    4 5 6 \\
        --object-a "gripper" \\
        --object-b "left table" \\
        --vertical-tilt
"""

import argparse
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
PIPELINE = str(REPO_DIR / "pipeline.py")


def _pump(proc, prefix, log_f):
    """Stream a process's stdout to console (with prefix) and to a log file."""
    for raw in iter(proc.stdout.readline, b""):
        line = raw.decode(errors="replace").rstrip("\n")
        out = f"[{prefix}] {line}\n"
        sys.stdout.write(out)
        sys.stdout.flush()
        log_f.write(out)
        log_f.flush()
    proc.stdout.close()


def main():
    ap = argparse.ArgumentParser(
        description="Run pipeline.py on several captures concurrently, "
                    "one GPU per capture.")
    ap.add_argument("--folders", nargs="+", required=True,
                    help="capture directories (must match length of --gpus)")
    ap.add_argument("--gpus", nargs="+", type=int, required=True,
                    help="GPU index per folder (must match length of --folders)")

    # Pipeline pass-through args. Required ones are mirrored as required;
    # everything else is optional and forwarded only if set.
    ap.add_argument("--object-a", required=True, help="passed through")
    ap.add_argument("--object-b", required=True, help="passed through")
    ap.add_argument("--object-a-point", nargs=2, type=float, metavar=("X", "Y"),
                    help="passed through")
    ap.add_argument("--start-from", "--startfrom", dest="start_from",
                    help="passed through; resume every folder from this pipeline step")
    ap.add_argument("--subsample-factor", type=int, help="passed through")
    ap.add_argument("--grid-spacing", type=int, help="passed through")
    ap.add_argument("--contact-config",
                    help="passed through; JSON file with contact_dist_m and min_pairs")
    ap.add_argument("--sam-audio-description", "--sam-audio-prompt",
                    dest="sam_audio_description",
                    help="passed through; explicit SAM-Audio text prompt")
    ap.add_argument("--sam-audio-mask",
                    choices=["none", "object_a", "object_b", "gripper", "union"],
                    help="passed through; default is pipeline.py's 'union'")
    ap.add_argument("--sam-audio-mask-object-b", action="store_true",
                    help="run SAM-Audio with only object_b's SAM2 mask "
                         "(passes --sam-audio-mask object_b)")
    ap.add_argument("--no-sam-audio-mask", action="store_true",
                    help="run SAM-Audio without a visual mask "
                         "(passes --sam-audio-mask none)")
    ap.add_argument("--no-sam-audio", action="store_true",
                    help="skip SAM-Audio and compute loudness on the original video audio")
    ap.add_argument("--calibration-mode",
                    choices=["gripper_mask_scale_offset", "global"],
                    help="passed through; default pipeline mode uses gripper mask scale+offset")
    ap.add_argument("--vertical-tilt", action="store_true", help="passed through")
    ap.add_argument(
        "--rotate-base-trajectory-x-camera-z-angle",
        action="store_true",
        help="deprecated alias for --rotate-base-trajectory-y-camera-z-angle",
    )
    ap.add_argument(
        "--rotate-base-trajectory-y-camera-z-angle",
        action="store_true",
        help="passed through; rotate final base-frame trajectory around +base Y",
    )

    args = ap.parse_args()

    if len(args.folders) != len(args.gpus):
        ap.error(f"--folders has {len(args.folders)} entries but --gpus has "
                 f"{len(args.gpus)} — must match (one GPU per folder).")
    if len(set(args.gpus)) != len(args.gpus):
        ap.error(f"--gpus has duplicate entries {args.gpus} — each folder "
                 f"must get its own GPU to avoid OOM.")
    if sum(bool(v) for v in [
        args.no_sam_audio_mask,
        args.sam_audio_mask_object_b,
        args.sam_audio_mask,
    ]) > 1:
        ap.error(
            "choose only one of --sam-audio-mask, "
            "--sam-audio-mask-object-b, or --no-sam-audio-mask"
        )

    procs = []   # (folder, gpu, proc)
    threads = []
    log_files = []

    for folder, gpu in zip(args.folders, args.gpus):
        folder = str(Path(folder).resolve())
        cmd = [sys.executable, PIPELINE, folder,
               "--object-a", args.object_a,
               "--object-b", args.object_b]
        if args.object_a_point:
            cmd += ["--object-a-point",
                    str(args.object_a_point[0]),
                    str(args.object_a_point[1])]
        if args.start_from:
            cmd += ["--start-from", args.start_from]
        if args.subsample_factor is not None:
            cmd += ["--subsample-factor", str(args.subsample_factor)]
        if args.grid_spacing is not None:
            cmd += ["--grid-spacing", str(args.grid_spacing)]
        if args.contact_config:
            cmd += ["--contact-config", args.contact_config]
        if args.sam_audio_description:
            cmd += ["--sam-audio-description", args.sam_audio_description]
        if args.no_sam_audio_mask:
            cmd += ["--sam-audio-mask", "none"]
        elif args.sam_audio_mask_object_b:
            cmd += ["--sam-audio-mask", "object_b"]
        elif args.sam_audio_mask:
            cmd += ["--sam-audio-mask", args.sam_audio_mask]
        if args.no_sam_audio:
            cmd += ["--no-sam-audio"]
        if args.calibration_mode:
            cmd += ["--calibration-mode", args.calibration_mode]
        if args.vertical_tilt:
            cmd += ["--vertical-tilt"]
        if (args.rotate_base_trajectory_y_camera_z_angle
                or args.rotate_base_trajectory_x_camera_z_angle):
            cmd += ["--rotate-base-trajectory-y-camera-z-angle"]

        env = os.environ.copy()
        # pipeline.py reads `GPU` and sets CUDA_VISIBLE_DEVICES from it for
        # every subprocess it spawns; setting GPU here is enough.
        env["GPU"] = str(gpu)

        log_path = Path(folder) / "batch_pipeline.log"
        log_f = open(log_path, "w")
        log_files.append(log_f)
        prefix = Path(folder).name

        print(f"[batch] launching pipeline on {folder}  GPU={gpu}")
        print(f"[batch]   log: {log_path}")
        print(f"[batch]   cmd: {' '.join(shlex.quote(a) for a in cmd)}")

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env)
        procs.append((folder, gpu, proc))

        t = threading.Thread(target=_pump, args=(proc, prefix, log_f),
                             daemon=True)
        t.start()
        threads.append(t)

    print(f"[batch] {len(procs)} pipelines running concurrently — "
          f"shared servers (molmopoint/sam2/sam-audio) will serialize "
          f"their requests internally.")

    results = []
    for folder, gpu, proc in procs:
        rc = proc.wait()
        results.append((folder, gpu, rc))

    for t in threads:
        t.join(timeout=5)
    for f in log_files:
        f.close()

    print("\n[batch] === summary ===")
    any_fail = False
    for folder, gpu, rc in results:
        if rc == 0:
            status = "OK"
        else:
            status = f"FAIL exit={rc}"
            any_fail = True
        print(f"[batch]   {Path(folder).name:30s}  GPU {gpu}  {status}")

    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()


'''
python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/force-aware-video-generation/c1 \
        /home/guanhuaji/force-aware-video-generation/c2 \
        /home/guanhuaji/force-aware-video-generation/c3 \
        /home/guanhuaji/force-aware-video-generation/c4 \
        /home/guanhuaji/force-aware-video-generation/c5 \
        /home/guanhuaji/force-aware-video-generation/c6 \
    --gpus 2 3 4 5 6 7 \
    --object-a "gripper" \
    --object-b "left table" \
    --vertical-tilt \
    --start-from contact

    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/force-aware-video-generation/results/capture_20260503_164542 \
        /home/guanhuaji/force-aware-video-generation/results/capture_20260503_164851 \
        /home/guanhuaji/force-aware-video-generation/results/capture_20260503_164954 \
    --gpus 2 3 4 \
    --object-a "blackboard eraser" \
    --object-b "whiteboard" \
    --vertical-tilt \
    --start-from contact


        python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders  /home/guanhuaji/force-aware-video-generation/results/capture_20260503_164851 \
    --gpus 6 \
    --object-a "blackboard eraser" \
    --object-b "whiteboard" \
    --vertical-tilt


    python /home/guanhuaji/force-aware-video-generation/pipeline.py \
        /home/guanhuaji/se/c1 \
        --object-a "gripper" \
        --object-b "table" \
        --vertical-tilt


    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/force-aware-video-generation/w/1 \
    /home/guanhuaji/force-aware-video-generation/w/2 \
    /home/guanhuaji/force-aware-video-generation/w/3 \
    /home/guanhuaji/force-aware-video-generation/w/4 \
    /home/guanhuaji/force-aware-video-generation/w/5 \
    --gpus 3 4 5 6 7 \
    --object-a "blackboard eraser" \
    --object-b "whiteboard" \
    --sam-audio-prompt "wiping" \
    --vertical-tilt \
    --sam-audio-mask none \
    --start-from sam_audio


        python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/force-aware-video-generation/w/6 \
    /home/guanhuaji/force-aware-video-generation/w/7 \
    /home/guanhuaji/force-aware-video-generation/w/8 \
    /home/guanhuaji/force-aware-video-generation/w/9 \
    /home/guanhuaji/force-aware-video-generation/w/10 \
    --gpus 3 4 5 6 7 \
    --object-a "blackboard eraser" \
    --object-b "whiteboard" \
    --sam-audio-prompt "the sound of using blackboard eraser to wipe whiteboard" \
    --vertical-tilt \
    --start-from sam_audio



    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/see/1 \
    /home/guanhuaji/see/2 \
    /home/guanhuaji/see/3 \
    /home/guanhuaji/see/4 \
    /home/guanhuaji/see/5 \
    --gpus 3 4 5 6 7 \
    --object-a "blackboard eraser" \
    --object-b "whiteboard" \
    --no-sam-audio

    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/see/6 \
    /home/guanhuaji/see/9 \
    --gpus 6 7 \
    --object-a "black plastic foam" \
    --object-b "whiteboard" \
    --no-sam-audio


    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/see/6 \
    /home/guanhuaji/see/7 \
    /home/guanhuaji/see/8 \
    /home/guanhuaji/see/9 \
    --gpus 2 3 4 5 \
    --object-a "black plastic foam" \
    --object-b "whiteboard" \
    --no-sam-audio \
    --start-from calibrate
    --vertical-tilt \


        python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/capture_20260506_190228 \
    --gpus 3 \
    --object-a "black plastic foam" \
    --object-b "whiteboard" \
    --no-sam-audio \
    --start-from contact


            python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/ss/7 \
    /home/guanhuaji/ss/8 \
    /home/guanhuaji/ss/9 \
    --gpus 3 4 5\
    --object-a "blackboard eraser between gripper" \
    --object-b "whiteboard" \
    --no-sam-audio


                python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/ss/2 \
    /home/guanhuaji/ss/3 \
    /home/guanhuaji/ss/4 \
    /home/guanhuaji/ss/5 \
    /home/guanhuaji/ss/6 \
    --gpus 3 4 5 6 7\
    --object-a "blackboard eraser between gripper" \
    --object-b "whiteboard" \
    --no-sam-audio \
    --start-from calibrate \
    --calibration-mode global \
    --vertical-tilt


                    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/ss/7 \
    /home/guanhuaji/ss/8 \
    /home/guanhuaji/ss/9 \
    --gpus 3 4 5\
    --object-a "blackboard eraser between gripper" \
    --object-b "whiteboard" \
    --no-sam-audio \
    --start-from calibrate \
    --calibration-mode global \
    --vertical-tilt \
    --rotate-base-trajectory-x-camera-z-angle


    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/ss/12 \
    --gpus 3 \
    --object-a "blackboard eraser between gripper" \
    --object-b "whiteboard" \
    --no-sam-audio \
    --calibration-mode global \
    --vertical-tilt \
    --rotate-base-trajectory-x-camera-z-angle


    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/capture_20260512_p16_notag \
    --gpus 3 \
    --object-a "yellow peeler" \
    --object-b "carrot" \
    --no-sam-audio \
    --calibration-mode global \
    --vertical-tilt


    python /home/guanhuaji/force-aware-video-generation/batch_pipeline.py \
    --folders /home/guanhuaji/capture_20260512_p8_notag \
        /home/guanhuaji/capture_20260512_p16_notag \
    --gpus 3 5 \
    --object-a "yellow peeler" \
    --object-b "carrot" \
    --no-sam-audio \
    --calibration-mode global \
    --vertical-tilt \
    --rotate-base-trajectory-y-camera-z-angle \
    --start-from contact
'''

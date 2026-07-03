#!/bin/bash
set -euo pipefail

# Compare two depth calibration methods: global (calibrate_depth.py) vs basebox (calibrate_depth_basebox.py)
# Runs steps 7-10 of the pipeline for each, then creates side-by-side comparison images.
#
# Usage:
#   bash run_calibration_comparison.sh capture_20260413_205802

CAPTURE="${1:?Usage: $0 <capture_dir>}"
CAPTURE=$(realpath "$CAPTURE")
REPO=$(dirname "$(realpath "$0")")

echo "=== Calibration Comparison ==="
echo "Capture: $CAPTURE"
echo "Repo:    $REPO"

# Shared inputs (from earlier pipeline steps)
RESULT="$CAPTURE/tracking/result.npz"
DEPTH_GT="$CAPTURE/depth.npy"
VIDEO="$CAPTURE/video.mp4"
GRIPPER_MASK="$CAPTURE/masks/gripper.npz"
MASK_A="$CAPTURE/masks/object_a.npz"
MASK_B="$CAPTURE/masks/object_b.npz"
T_ROBOT="$CAPTURE/T_robot_camera.json"

# Output dirs
DIR_A="$CAPTURE/_cmp_global"
DIR_B="$CAPTURE/_cmp_basebox"

for D in "$DIR_A" "$DIR_B"; do
    mkdir -p "$D/tracking" "$D/overlays"
done

# ==============================
#  Method A: Global (calibrate_depth.py)
# ==============================
echo ""
echo "=============================="
echo "  Method A: Global"
echo "=============================="

echo "--- step 7: calibrate (global) ---"
python "$REPO/calibrate_depth.py" \
    --result "$RESULT" \
    --depth-gt "$DEPTH_GT" \
    --output "$DIR_A/tracking/calibrated_result.npz" \
    --vis-output "$DIR_A/overlays/depth_calibration.png" \
    --max-depth 1.0

echo "--- step 8b: extract gripper trajectory ---"
python "$REPO/extract_gripper_trajectory.py" \
    --calibrated "$DIR_A/tracking/calibrated_result.npz" \
    --original "$RESULT" \
    --gripper-mask "$GRIPPER_MASK" \
    --video "$VIDEO" \
    --output "$DIR_A/tracking/gripper_trajectory.npz" \
    --vis-output "$DIR_A/overlays/gripper_trajectory.png" \
    --overlay-output "$DIR_A/overlays/gripper_pose.mp4" \
    --subsample-factor 6

echo "--- step 9: contact detection ---"
python "$REPO/detect_contact.py" \
    --calibrated "$DIR_A/tracking/calibrated_result.npz" \
    --mask-a "$MASK_A" \
    --mask-b "$MASK_B" \
    --video "$VIDEO" \
    --output "$DIR_A/tracking/contact.npz" \
    --overlay-output "$DIR_A/overlays/contact.mp4" \
    --subsample-factor 6

echo "--- step 10: transform to base ---"
python "$REPO/transform_to_base.py" \
    --trajectory "$DIR_A/tracking/gripper_trajectory.npz" \
    --contact "$DIR_A/tracking/contact.npz" \
    --t-robot-camera "$T_ROBOT" \
    --output "$DIR_A/tracking/gripper_trajectory_base.npz" \
    --vis-output "$DIR_A/overlays/gripper_base.png"

# ==============================
#  Method B: Basebox (calibrate_depth_basebox.py)
# ==============================
echo ""
echo "=============================="
echo "  Method B: Basebox"
echo "=============================="

echo "--- step 7: calibrate (basebox) ---"
python "$REPO/calibrate_depth_basebox.py" "$CAPTURE" \
    --output "$DIR_B/tracking/calibrated_result.npz"

echo "--- step 8b: extract gripper trajectory ---"
python "$REPO/extract_gripper_trajectory.py" \
    --calibrated "$DIR_B/tracking/calibrated_result.npz" \
    --original "$RESULT" \
    --gripper-mask "$GRIPPER_MASK" \
    --video "$VIDEO" \
    --output "$DIR_B/tracking/gripper_trajectory.npz" \
    --vis-output "$DIR_B/overlays/gripper_trajectory.png" \
    --overlay-output "$DIR_B/overlays/gripper_pose.mp4" \
    --subsample-factor 6

echo "--- step 9: contact detection ---"
python "$REPO/detect_contact.py" \
    --calibrated "$DIR_B/tracking/calibrated_result.npz" \
    --mask-a "$MASK_A" \
    --mask-b "$MASK_B" \
    --video "$VIDEO" \
    --output "$DIR_B/tracking/contact.npz" \
    --overlay-output "$DIR_B/overlays/contact.mp4" \
    --subsample-factor 6

echo "--- step 10: transform to base ---"
python "$REPO/transform_to_base.py" \
    --trajectory "$DIR_B/tracking/gripper_trajectory.npz" \
    --contact "$DIR_B/tracking/contact.npz" \
    --t-robot-camera "$T_ROBOT" \
    --output "$DIR_B/tracking/gripper_trajectory_base.npz" \
    --vis-output "$DIR_B/overlays/gripper_base.png"

# ==============================
#  Combine comparison images
# ==============================
echo ""
echo "=============================="
echo "  Creating comparison images"
echo "=============================="

python "$REPO/combine_calibration_comparison.py" \
    --dir-a "$DIR_A/overlays" \
    --dir-b "$DIR_B/overlays" \
    --output-dir "$CAPTURE/overlays"

echo ""
echo "=== Done! ==="
echo "Comparison images saved to: $CAPTURE/overlays/compare_*.png"

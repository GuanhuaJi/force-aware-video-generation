#!/usr/bin/env python3
"""Interactive point cloud visualization from depth + RGB image.

Back-projects a depth map to 3D using camera intrinsics, colors each point
with the corresponding RGB pixel, and generates an interactive Three.js viewer
as a self-contained HTML file with proper WebGL depth testing.

Usage:
    python visualize_pointcloud.py <capture_folder>
    python visualize_pointcloud.py <capture_folder> --max-depth 1.5 --downsample 4
"""

import argparse
import base64
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def backproject_depth(depth, K, max_depth=None):
    """Back-project depth map to 3D point cloud.

    Args:
        depth: (H, W) float32 depth map in meters.
        K: (3, 3) camera intrinsic matrix.
        max_depth: discard points beyond this depth.

    Returns:
        points: (N, 3) xyz in camera frame.
        mask: (H, W) bool, which pixels were kept.
    """
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    v, u = np.mgrid[0:H, 0:W]
    valid = depth > 0
    if max_depth is not None:
        valid &= depth < max_depth

    d = depth[valid]
    x = (u[valid] - cx) / fx * d
    y = (v[valid] - cy) / fy * d
    z = d

    points = np.stack([x, y, z], axis=-1)
    return points, valid


THREEJS_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Point Cloud — {title}</title>
<style>
  body {{ margin: 0; overflow: hidden; background: #1a1a2e; }}
  canvas {{ display: block; }}
  #info {{
    position: absolute; top: 10px; left: 10px; color: #ccc;
    font: 14px monospace; background: rgba(0,0,0,0.6); padding: 8px 12px;
    border-radius: 4px; pointer-events: none;
  }}
  #controls {{
    position: absolute; bottom: 10px; left: 10px; color: #ccc;
    font: 12px monospace; background: rgba(0,0,0,0.6); padding: 8px 12px;
    border-radius: 4px;
  }}
  #controls label {{ margin-right: 16px; }}
  #loading {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    color: #fff; font: 24px monospace;
  }}
</style>
</head>
<body>
<div id="loading">Loading point cloud...</div>
<div id="info" style="display:none">{title} — {num_points} points</div>
<div id="controls" style="display:none">
  <label>Point size: <input type="range" id="sizeSlider" min="0.5" max="8" step="0.5" value="{point_size}"></label>
</div>

<script src="https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.170.0/examples/js/controls/OrbitControls.js"></script>
<script>
(function() {{
  var b64 = "{data_b64}";
  var raw = atob(b64);
  var bytes = new Uint8Array(raw.length);
  for (var i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  var buf = bytes.buffer;
  var N = {num_points};

  var positions = new Float32Array(buf, 0, N * 3);
  var colorBytes = new Uint8Array(buf, N * 3 * 4, N * 3);

  // Scene
  var scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1a1a2e);

  // Camera
  var camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 100);
  camera.position.set(0, 0, -1.5);
  camera.up.set(0, -1, 0);

  // Renderer
  var renderer = new THREE.WebGLRenderer({{ antialias: true }});
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(window.devicePixelRatio);
  document.body.appendChild(renderer.domElement);

  // Point cloud geometry
  var geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  var colorsFloat = new Float32Array(N * 3);
  for (var i = 0; i < N * 3; i++) colorsFloat[i] = colorBytes[i] / 255.0;
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colorsFloat, 3));

  var material = new THREE.PointsMaterial({{
    size: {point_size},
    vertexColors: true,
    sizeAttenuation: true,
    depthWrite: true,
    depthTest: true,
  }});

  var cloud = new THREE.Points(geometry, material);
  scene.add(cloud);

  // Center the cloud
  geometry.computeBoundingBox();
  var center = new THREE.Vector3();
  geometry.boundingBox.getCenter(center);
  cloud.position.sub(center);
  camera.lookAt(0, 0, 0);

  // Controls
  var controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.1;
  controls.target.set(0, 0, 0);

  // Axes helper
  scene.add(new THREE.AxesHelper(0.15));

  // UI
  document.getElementById('loading').style.display = 'none';
  document.getElementById('info').style.display = 'block';
  document.getElementById('controls').style.display = 'block';

  document.getElementById('sizeSlider').addEventListener('input', function(e) {{
    material.size = parseFloat(e.target.value);
  }});

  window.addEventListener('resize', function() {{
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }});

  function animate() {{
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="Interactive point cloud viewer")
    ap.add_argument("capture_dir", help="Folder with depth.npy and image.png")
    ap.add_argument("--max-depth", type=float, default=2.0, help="Max depth in meters (default: 2.0)")
    ap.add_argument("--downsample", type=int, default=2, help="Downsample factor (default: 2)")
    ap.add_argument("--point-size", type=float, default=2.0, help="Point size (default: 2.0)")
    args = ap.parse_args()

    capture_dir = Path(args.capture_dir).resolve()
    depth_path = capture_dir / "depth.npy"
    image_path = capture_dir / "image.png"

    print(f"Loading depth from {depth_path} ...")
    depth = np.load(str(depth_path))
    print(f"Loading image from {image_path} ...")
    image = np.array(Image.open(str(image_path)))

    H, W = depth.shape
    print(f"Resolution: {W}x{H}, depth range: [{depth[depth > 0].min():.3f}, {depth.max():.3f}] m")

    # Intrinsics — scale from inference resolution to original resolution
    cal_path = capture_dir / "tracking" / "calibrated_result.npz"
    if cal_path.exists():
        cal = np.load(str(cal_path))
        K_inf = cal["intrinsics"][0].copy()
        H_inf, W_inf = cal["depths"].shape[1], cal["depths"].shape[2]
        K = K_inf.copy()
        K[0, 0] *= W / W_inf
        K[0, 2] *= W / W_inf
        K[1, 1] *= H / H_inf
        K[1, 2] *= H / H_inf
        print(f"Intrinsics scaled from {W_inf}x{H_inf} -> {W}x{H}")
    else:
        fx = fy = 900.0
        cx, cy = W / 2, H / 2
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        print("WARNING: no calibrated_result.npz found, using fallback intrinsics")

    print(f"K:\n{K}")

    # Downsample
    ds = args.downsample
    if ds > 1:
        depth = depth[::ds, ::ds]
        image = image[::ds, ::ds]
        K_ds = K.copy()
        K_ds[0, :] /= ds
        K_ds[1, :] /= ds
    else:
        K_ds = K

    # Back-project
    print(f"Back-projecting (max_depth={args.max_depth}m, downsample={ds}x) ...")
    points, valid = backproject_depth(depth, K_ds, max_depth=args.max_depth)
    colors = image[valid]  # (N, 3) uint8

    N = len(points)
    print(f"Points: {N:,}")

    # Pack binary: float32 positions (N*3) + uint8 colors (N*3)
    pos_bytes = points.astype(np.float32).tobytes()
    col_bytes = colors.astype(np.uint8).tobytes()
    data_b64 = base64.b64encode(pos_bytes + col_bytes).decode("ascii")

    html = THREEJS_HTML.format(
        title=capture_dir.name,
        num_points=f"{N:,}",
        point_size=args.point_size,
        data_b64=data_b64,
    )

    output_html = str(capture_dir / "pointcloud.html")
    Path(output_html).write_text(html)
    print(f"Saved -> {output_html}")
    print(f"Open http://localhost:8899/pointcloud.html to view.")


if __name__ == "__main__":
    main()

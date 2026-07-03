"""Video and overlay helpers used by the pipeline steps."""

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw

from favg import log


def extract_first_frame(video_path, output_path):
    """Extract the first frame from a video."""
    frame = iio.imread(str(video_path), index=0, plugin="pyav")
    Image.fromarray(frame).save(output_path)
    log(f"first frame -> {output_path}")
    return output_path


def truncate_video(input_path, output_path):
    """Drop the first video frame and the matching 1/fps slice of audio.

    Re-encodes video (h264) and audio (aac). Note: depth.npy is NOT touched
    here — it was captured aligned to the *original* frame 0, so after this
    truncation the calibrate_depth step will compare depth.npy against what
    used to be frame 1 of the original video.
    """
    import av
    in_c = av.open(str(input_path))
    in_v = in_c.streams.video[0]
    fps = in_v.average_rate
    fps_f = float(fps)
    audio_skip_sec = 1.0 / fps_f
    has_audio = len(in_c.streams.audio) > 0

    out_c = av.open(str(output_path), mode="w")
    out_v = out_c.add_stream("h264", rate=fps)
    out_v.width = in_v.codec_context.width
    out_v.height = in_v.codec_context.height
    out_v.pix_fmt = "yuv420p"
    # Encode with an explicit 1/fps time base and per-frame pts. Leaving
    # pts=None lets PyAV assign garbage timestamps (average_rate ends up in
    # the thousands), which poisons every fps-derived quantity downstream.
    from fractions import Fraction
    out_v.codec_context.time_base = Fraction(1, 1) / fps

    out_a = None
    if has_audio:
        in_a = in_c.streams.audio[0]
        out_a = out_c.add_stream("aac", rate=in_a.codec_context.sample_rate)
        out_a.layout = in_a.codec_context.layout

    n_in = 0
    n_out = 0
    for i, frame in enumerate(in_c.decode(in_v)):
        n_in += 1
        if i == 0:
            continue
        frame.pts = n_out
        frame.time_base = out_v.codec_context.time_base
        for pkt in out_v.encode(frame):
            out_c.mux(pkt)
        n_out += 1
    for pkt in out_v.encode():
        out_c.mux(pkt)
    in_c.close()

    if has_audio:
        in_c2 = av.open(str(input_path))
        in_a2 = in_c2.streams.audio[0]
        for frame in in_c2.decode(in_a2):
            if frame.pts is None:
                continue
            t_sec = float(frame.pts * in_a2.time_base)
            if t_sec < audio_skip_sec:
                continue
            frame.pts = None
            for pkt in out_a.encode(frame):
                out_c.mux(pkt)
        for pkt in out_a.encode():
            out_c.mux(pkt)
        in_c2.close()

    out_c.close()
    log(f"truncated video: {n_in} -> {n_out} frames "
        f"(dropped frame 0, audio offset by {audio_skip_sec*1000:.1f} ms) -> {output_path}")
    return output_path


def video_fps_and_duration(video_path):
    """Return (fps, duration_sec) of a video."""
    import av
    container = av.open(str(video_path))
    vstream = container.streams.video[0]
    fps = float(vstream.average_rate)
    duration = float(vstream.duration * vstream.time_base)
    container.close()
    return fps, duration


def draw_points_overlay(image_path, objects, output_path):
    """Draw labeled points for multiple objects onto the image.

    objects: list of (label, points, color) where points is the raw molmopoint output.
    """
    image = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = image.size
    r = max(10, min(w, h) // 30)
    lw = max(3, r // 3)

    for label, points, color in objects:
        for pt in points:
            # molmopoint returns [confidence, ?, x, y]
            x, y = pt[-2], pt[-1]
            if np.isnan(x) or np.isnan(y):
                continue
            fill = color + (180,)
            outline = (255, 255, 255, 255)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=lw)
            draw.line((x - r * 1.5, y, x + r * 1.5, y), fill=outline, width=lw)
            draw.line((x, y - r * 1.5, x, y + r * 1.5), fill=outline, width=lw)
            draw.text((x + r + 4, y - r - 4), label, fill=outline)

    composed = Image.alpha_composite(image, overlay).convert("RGB")
    composed.save(output_path)
    log(f"overlay saved -> {output_path}")
    return output_path


def draw_boxes_overlay(image_path, boxes, scores, label, output_path):
    """Draw labeled bounding boxes onto the image."""
    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    lw = max(3, min(img.size) // 150)
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0, 255), width=lw)
        draw.text((x1, y1 - 12), f"{label} {score:.2f}", fill=(0, 255, 0, 255))
    Image.alpha_composite(img, overlay).convert("RGB").save(output_path)
    log(f"  {label} overlay -> {output_path}")
    return output_path

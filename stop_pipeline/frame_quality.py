"""Reject obvious decoder artifacts before selecting a frame for zone checks."""

import cv2
import numpy as np


def frame_problem(frame):
    gray = cv2.cvtColor(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32)
    vertical = np.abs(np.diff(gray, axis=0))
    # Concealment in damaged H.264 sometimes stretches one row over a large band.
    strips = vertical.reshape(239, 8, 40).mean(axis=2)
    for threshold, min_height in ((1.1, 8), (2.2, 20)):
        repeated = (strips <= threshold).sum(axis=1) >= 6
        runs = np.diff(np.flatnonzero(np.r_[True, repeated[1:] != repeated[:-1], True]))
        if max(runs[::2] if repeated[0] else runs[1::2], default=0) >= min_height:
            return "repeated_scanlines"
    tiles = gray.reshape(8, 30, 8, 40)
    if np.mean(tiles.std(axis=(1, 3)) < 2.0) >= 0.55:
        return "large_flat_regions"
    return None


def position_checks(capture, times):
    """Yield requested position, decoded frame, and any obvious quality problem."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0 or total <= 0:
        for _ in range(12):
            ok, frame = capture.read()
            if not ok:
                break
            yield None, frame, frame_problem(frame)
        return
    positions = sorted({min(total - 1, max(0, round(seconds * fps))) for seconds in times})
    for index in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        yield round(index / fps, 3), frame if ok else None, frame_problem(frame) if ok else "decode_failed"


def preview_frames(capture):
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = capture.get(cv2.CAP_PROP_FPS)
    duration = total / fps if np.isfinite(total) and np.isfinite(fps) and fps > 0 and total > 0 else 0
    attempts, good = [], []
    for target in sorted({0, duration * .25, duration * .5, duration * .75, duration * .9}):
        offsets = (0, 1, 3, 7, 15, 30, 60) if target == 0 else (0, 1, 3, 7)
        for seconds, frame, problem in position_checks(capture, (target + offset for offset in offsets)):
            attempts.append({"seconds": seconds, "problem": problem})
            if problem is None and all(old != seconds for old, _ in good):
                good.append((seconds, frame))
                break
    return good, attempts

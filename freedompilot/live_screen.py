from __future__ import annotations

import threading
import time
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageGrab

from .config import CONFIG
from .screen import Screenshot, make_screenshot

PREVIEW_WIDTH = 360
_FINGERPRINT_SIZE = (64, 36)


def _fingerprint(img: Image.Image) -> np.ndarray:
    """Tiny grayscale fingerprint used for cheap screen-change detection."""
    return np.asarray(img.convert("L").resize(_FINGERPRINT_SIZE, Image.BILINEAR), dtype=np.float32)


class LiveScreen:
    """Continuously captures the primary screen in a background thread.

    The rest of FreedomPilot (agent, preview window) can ask for the freshest frame
    at any moment instead of waiting for a screenshot per request.  Every frame
    is also compared with the previous one (tiny grayscale thumbnail) so the
    agent can tell whether the screen changed while the vision model was
    thinking or after its last action.
    """

    def __init__(self, fps: float | None = None, change_threshold: float | None = None) -> None:
        try:
            self.fps = max(1.0, min(15.0, float(fps if fps is not None else CONFIG.live_screen_fps)))
        except Exception:
            self.fps = 5.0
        try:
            thr = change_threshold if change_threshold is not None else CONFIG.live_change_threshold
            self.change_threshold = float(thr)
        except Exception:
            self.change_threshold = 3.0

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self._seq = 0
        self._ts = 0.0
        self._image: Optional[Image.Image] = None       # latest full RGB frame (immutable)
        self._preview: Optional[Image.Image] = None     # latest thumbnail (immutable)
        self._shot: Optional[Screenshot] = None         # cached vision JPEG for _image
        self._shot_seq = -1
        self._gray: Optional[np.ndarray] = None
        self._change_score = 0.0
        self._significant_changes = 0
        self._last_change_ts = 0.0
        self._last_error = ""
        self._capture_ms = 0.0
        self._frames_total = 0
        self._fps_measured = 0.0
        self._last_frame_mono = 0.0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._wake.clear()
        self._thread = threading.Thread(target=self._run, name="freedompilot-live-screen", daemon=True)
        self._thread.start()

    def wake(self) -> None:
        """Попросить поток кадров снять свежий кадр прямо сейчас, не ожидая очередного тика."""
        self._wake.set()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._cond:
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._thread = None

    @property
    def alive(self) -> bool:
        t = self._thread
        return bool(t is not None and t.is_alive())

    # ------------------------------------------------------------------ capture loop
    def _run(self) -> None:
        interval = 1.0 / self.fps
        while not self._stop.is_set():
            t0 = time.time()
            mono = time.monotonic()
            try:
                img = ImageGrab.grab()
                if img.mode != "RGB":
                    img = img.convert("RGB")

                # Small grayscale fingerprint of the real screen (without our cursor)
                # to detect real screen changes cheaply.
                gray = _fingerprint(img)
                prev = self._gray
                score = float(np.mean(np.abs(gray - prev))) if prev is not None else 0.0
                significant = bool(prev is not None and score >= self.change_threshold)

                # Отдельный курсор агента впечатываем в кадр потока: его видит и модель,
                # и окно живого предпросмотра.
                try:
                    from . import agent_cursor

                    img = img.copy()
                    agent_cursor.draw_on(img)
                except Exception:
                    pass

                # Thumbnail for the live preview window.
                pw = PREVIEW_WIDTH
                ph = max(1, int(round(img.height * pw / max(1, img.width))))
                preview = img.resize((pw, ph), Image.BILINEAR)

                dt = (mono - self._last_frame_mono) if self._last_frame_mono > 0 else 0.0
                self._last_frame_mono = mono
                inst_fps = 1.0 / dt if dt > 1e-3 else float(self.fps)
                inst_fps = max(0.1, min(60.0, inst_fps))

                now = time.time()
                with self._cond:
                    if self._stop.is_set():
                        break
                    self._seq += 1
                    self._ts = now
                    self._image = img
                    self._preview = preview
                    self._gray = gray
                    self._change_score = score
                    self._shot = None
                    self._shot_seq = -1
                    self._capture_ms = (now - t0) * 1000.0
                    self._frames_total += 1
                    self._fps_measured = (
                        inst_fps if self._fps_measured <= 0 else (0.85 * self._fps_measured + 0.15 * inst_fps)
                    )
                    self._last_error = ""
                    if significant:
                        self._significant_changes += 1
                        self._last_change_ts = now
                    self._cond.notify_all()
            except Exception as e:  # screen locked, session closed, etc.
                with self._cond:
                    self._last_error = str(e)
                    self._cond.notify_all()
            elapsed = time.time() - t0
            if self._stop.is_set():
                break
            # Спим до следующего тика, но просыпаемся сразу по wake() — свежий кадр после действия
            # агента приходит без ожидания до 200 мс (тик живого потока 5 кадр/с).
            if self._wake.wait(max(0.01, interval - elapsed)):
                self._wake.clear()

    # ------------------------------------------------------------------ queries
    def _stats_unlocked(self) -> dict[str, Any]:
        now = time.time()
        return {
            "seq": self._seq,
            "ts": self._ts,
            "age": (now - self._ts) if self._ts else 999.0,
            "fps": self.fps,
            "fps_measured": self._fps_measured,
            "change_score": self._change_score,
            "change_threshold": self.change_threshold,
            "significant_changes": self._significant_changes,
            "last_change_ts": self._last_change_ts,
            "error": self._last_error,
            "capture_ms": self._capture_ms,
            "frames_total": self._frames_total,
            "alive": self.alive,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats_unlocked()

    def seq(self) -> int:
        with self._lock:
            return self._seq

    def significant_changes(self) -> int:
        with self._lock:
            return self._significant_changes

    def latest_preview(self) -> tuple[Optional[Image.Image], dict[str, Any]]:
        """Return (thumbnail or None, stats) for the live preview window."""
        with self._lock:
            return self._preview, self._stats_unlocked()

    def wait_next_frame(self, after_seq: int, timeout: float = 0.6) -> bool:
        """Block until a frame newer than ``after_seq`` was captured (or timeout)."""
        deadline = time.time() + max(0.0, float(timeout))
        with self._cond:
            while self._seq <= int(after_seq):
                remaining = deadline - time.time()
                if remaining <= 0 or self._stop.is_set():
                    return False
                self._cond.wait(timeout=min(remaining, 0.05))
            return True

    def diff_to_shot(self, shot: Screenshot) -> tuple[float, int]:
        """Mean absolute grayscale difference (0..255) between the latest live frame and a screenshot.

        Returns ``(score, current_seq)``.  A high score means the screen has
        changed a lot since the screenshot was taken (the screenshot is stale).
        """
        try:
            ref = _fingerprint(shot.image)
        except Exception:
            return 0.0, self.seq()
        with self._lock:
            cur = self._gray
            seq = self._seq
        if cur is None:
            return 0.0, seq
        return float(np.mean(np.abs(cur - ref))), seq

    def snapshot(self, max_age: float = 0.5, wait_timeout: float = 1.0) -> tuple[Screenshot, dict[str, Any]]:
        """Return the freshest vision-ready screenshot + metadata.

        If the newest captured frame is older than ``max_age`` seconds (e.g. the
        capture thread is stalled), waits briefly for a newer frame.
        """
        deadline = time.time() + max(0.0, float(wait_timeout))
        with self._cond:
            while True:
                now = time.time()
                if self._image is not None and (now - self._ts) <= max_age:
                    break
                remaining = deadline - now
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, 0.05))
            if self._image is None:
                err = self._last_error or "кадры ещё не получены"
                raise RuntimeError(f"Живой поток экрана недоступен: {err}")
            if self._shot is None or self._shot_seq != self._seq:
                self._shot = make_screenshot(self._image)
                self._shot_seq = self._seq
            shot = self._shot
            meta = {
                "seq": self._seq,
                "ts": self._ts,
                "age": time.time() - self._ts,
                "fps": self.fps,
                "fps_measured": self._fps_measured,
                "change_score": self._change_score,
                "significant_changes": self._significant_changes,
                "last_change_ts": self._last_change_ts,
                "capture_ms": self._capture_ms,
                "frames_total": self._frames_total,
            }
            return shot, meta

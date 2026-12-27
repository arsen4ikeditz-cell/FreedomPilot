from __future__ import annotations

import base64
import ctypes
import io
import os
from dataclasses import dataclass

from PIL import Image, ImageGrab

from .config import CONFIG


def enable_dpi_awareness() -> None:
    """Make Tk, screenshots and pyautogui all use physical pixels."""
    if os.name != "nt":
        return
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass
class Screenshot:
    image: Image.Image          # scaled image that is sent to the model
    b64: str                    # JPEG base64 of ``image``
    width: int                  # image width (model coordinate space)
    height: int                 # image height (model coordinate space)
    screen_width: int           # real screen width
    screen_height: int          # real screen height
    scale_x: float              # screen / image
    scale_y: float

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        sx = int(round(float(x) * self.scale_x))
        sy = int(round(float(y) * self.scale_y))
        sx = max(0, min(self.screen_width - 1, sx))
        sy = max(0, min(self.screen_height - 1, sy))
        return sx, sy


def make_screenshot(
    img: Image.Image,
    *,
    max_width: int | None = None,
    max_height: int | None = None,
    jpeg_quality: int = 85,
) -> Screenshot:
    """Turn an already captured RGB image into a vision-ready Screenshot."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    sw, sh = img.size

    max_w = int(max_width or CONFIG.vision_max_width or 1280)
    max_h = int(max_height or CONFIG.vision_max_height or 720)
    ratio = min(max_w / sw, max_h / sh, 1.0)
    if ratio < 1.0:
        # BICUBIC вместо LANCZOS: замер на этом ПК (1920x1080 → 1280x720 + JPEG q85) —
        # LANCZOS 0.032 с, BICUBIC 0.014 с, размер кадра почти тот же (≈109 КБ против 115 КБ).
        img = img.resize((max(1, int(round(sw * ratio))), max(1, int(round(sh * ratio)))), Image.BICUBIC)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    iw, ih = img.size
    return Screenshot(
        image=img,
        b64=b64,
        width=iw,
        height=ih,
        screen_width=sw,
        screen_height=sh,
        scale_x=sw / float(iw),
        scale_y=sh / float(ih),
    )


def capture_screen(
    max_width: int | None = None,
    max_height: int | None = None,
    jpeg_quality: int = 85,
) -> Screenshot:
    """Grab the primary screen, downscale it and encode as JPEG base64."""
    img = ImageGrab.grab()
    if img.mode != "RGB":
        img = img.convert("RGB")
    # Отдельный курсор агента впечатываем в кадр, чтобы модель видела свой указатель.
    try:
        from . import agent_cursor

        # ImageGrab.grab() уже отдаёт свежий кадр — копия не нужна, рисуем курсор прямо на нём.
        agent_cursor.draw_on(img)
    except Exception:
        pass
    return make_screenshot(
        img,
        max_width=max_width,
        max_height=max_height,
        jpeg_quality=jpeg_quality,
    )


# ---------------------------------------------------------------------------
# Windows window helpers for the overlay
# ---------------------------------------------------------------------------

def _get_root_hwnd(widget) -> int:
    hwnd = int(widget.winfo_id())
    try:
        user32 = ctypes.windll.user32
        root = user32.GetAncestor(hwnd, 2)  # GA_ROOT
        if root:
            return int(root)
    except Exception:
        pass
    return hwnd


def _get_long_ptr(hwnd: int, index: int) -> int:
    user32 = ctypes.windll.user32
    try:
        fn = user32.GetWindowLongPtrW
        fn.restype = ctypes.c_longlong
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
        return int(fn(ctypes.c_void_p(hwnd), index))
    except Exception:
        return int(user32.GetWindowLongW(ctypes.c_void_p(hwnd), index))


def _set_long_ptr(hwnd: int, index: int, value: int) -> None:
    user32 = ctypes.windll.user32
    try:
        fn = user32.SetWindowLongPtrW
        fn.restype = ctypes.c_longlong
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong]
        fn(ctypes.c_void_p(hwnd), index, value)
    except Exception:
        user32.SetWindowLongW(ctypes.c_void_p(hwnd), index, value)


def exclude_from_capture(widget) -> None:
    """Hide an overlay window from screen captures (WDA_EXCLUDEFROMCAPTURE)."""
    if os.name != "nt":
        return
    if os.environ.get("FREEDOMPILOT_OVERLAY_CAPTURE", "0") == "1":
        return
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity(ctypes.c_void_p(_get_root_hwnd(widget)), 0x11)
    except Exception:
        pass


def make_click_through(widget) -> None:
    """Make an overlay window click-through, non-activating and topmost."""
    if os.name != "nt":
        return
    try:
        hwnd = _get_root_hwnd(widget)
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        ex = _get_long_ptr(hwnd, GWL_EXSTYLE)
        _set_long_ptr(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        user32 = ctypes.windll.user32
        SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010
        user32.SetWindowPos(ctypes.c_void_p(hwnd), ctypes.c_void_p(-1), 0, 0, 0, 0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
    except Exception:
        pass


def set_click_through(widget, enabled: bool = True) -> None:
    """Включить/выключить «прозрачность для мыши»: клики проходят сквозь окно к тому, что под ним.

    Нужно агенту во время работы: его собственные панели (оверлей, превью) исключены из скриншотов,
    но физически лежат поверх экрана и без этого перехватывали бы клики по элементам под ними.
    """
    if os.name != "nt":
        return
    try:
        hwnd = _get_root_hwnd(widget)
        GWL_EXSTYLE = -20
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_LAYERED = 0x00080000
        user32 = ctypes.windll.user32
        ex = _get_long_ptr(hwnd, GWL_EXSTYLE)
        if enabled:
            if not (ex & WS_EX_LAYERED):
                # Обычное (не layered) окно делаем layered с полной непрозрачностью,
                # иначе на нём WS_EX_TRANSPARENT не пропускает клики сквозь.
                _set_long_ptr(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT)
                user32.SetLayeredWindowAttributes(ctypes.c_void_p(hwnd), 0, 255, 0x00000002)  # LWA_ALPHA
            else:
                # Уже layered (например, с -transparentcolor): только добавляем бит прозрачности для мыши,
                # не трогая цвета/прозрачность окна.
                _set_long_ptr(hwnd, GWL_EXSTYLE, ex | WS_EX_TRANSPARENT)
        else:
            _set_long_ptr(hwnd, GWL_EXSTYLE, ex & ~WS_EX_TRANSPARENT)
        try:
            SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_FRAMECHANGED = (
                0x0002, 0x0001, 0x0004, 0x0010, 0x0020,
            )
            user32.SetWindowPos(
                ctypes.c_void_p(hwnd), 0, 0, 0, 0, 0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
        except Exception:
            pass
    except Exception:
        pass


def make_tool_window(widget) -> None:
    """Keep a window out of the taskbar and Alt-Tab list."""
    if os.name != "nt":
        return
    try:
        hwnd = _get_root_hwnd(widget)
        GWL_EXSTYLE = -20
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_APPWINDOW = 0x00040000
        ex = _get_long_ptr(hwnd, GWL_EXSTYLE)
        ex = (ex | WS_EX_TOOLWINDOW) & ~WS_EX_APPWINDOW
        _set_long_ptr(hwnd, GWL_EXSTYLE, ex)
    except Exception:
        pass

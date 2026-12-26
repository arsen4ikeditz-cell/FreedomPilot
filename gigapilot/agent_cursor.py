from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Собственный (отдельный) курсор агента.
#
# Он НЕ является системным курсором: мышь пользователя не двигается. Положение
# курсора агента хранится здесь, рисуется поверх экрана в прозрачном окне
# (AgentCursorOverlay) и впечатывается в кадры видеопотока (LiveScreen /
# capture_screen), чтобы модель видела свой указатель на каждом кадре.
# ---------------------------------------------------------------------------

_CUR_FILL = (61, 220, 132)    # #3DDC84 — ярко-зелёная стрелка ГигаЧат (Сбер)
_CUR_EDGE = (255, 255, 255)   # белая окантовка (читается на любом фоне)
_CUR_SHADOW = (6, 59, 34)     # #063B22 — тёмно-зелёная тень-подложка
_CUR_CORE = (255, 255, 255)   # блик в точке острия
_CUR_CORE_EDGE = (31, 138, 76)  # #1F8A4C — обводка точки острия

# Геометрия стрелки относительно её острия (0, 0) при масштабе 1.0.
_ARROW_REL: tuple[tuple[float, float], ...] = (
    (0.0, 0.0), (0.0, 21.0), (5.2, 16.4), (8.8, 24.4), (12.6, 22.8), (9.0, 14.8), (15.6, 14.8),
)

_lock = threading.Lock()
_state: dict[str, Any] = {"x": None, "y": None, "visible": False}
_hook: Optional[Callable[[str, dict[str, Any]], None]] = None


def arrow_points(x: float, y: float, s: float = 1.0) -> list[tuple[float, float]]:
    """Точки стрелки курсора с остриём в (x, y)."""
    return [(x + px * s, y + py * s) for px, py in _ARROW_REL]


def set_hook(hook: Optional[Callable[[str, dict[str, Any]], None]]) -> None:
    """Зарегистрировать обработчик событий курсора (move/click/hide)."""
    global _hook
    _hook = hook


def _emit(event: str, data: dict[str, Any]) -> None:
    h = _hook
    if h is not None:
        try:
            h(event, data)
        except Exception:
            pass


def move(x: int, y: int) -> None:
    """Переместить курсор агента (пользовательскую мышь не трогаем)."""
    try:
        ix, iy = int(x), int(y)
    except Exception:
        return
    with _lock:
        _state["x"] = ix
        _state["y"] = iy
        _state["visible"] = True
    _emit("move", {"x": ix, "y": iy})


def click(x: int, y: int, button: str = "left") -> None:
    """Показать клик курсором агента в точке (x, y)."""
    try:
        ix, iy = int(x), int(y)
    except Exception:
        return
    with _lock:
        _state["x"] = ix
        _state["y"] = iy
        _state["visible"] = True
    _emit("click", {"x": ix, "y": iy, "button": str(button or "left")})


def hide() -> None:
    """Скрыть курсор агента (задача завершена / остановка)."""
    with _lock:
        _state["visible"] = False
    _emit("hide", {})


def get_pos() -> Optional[tuple[int, int]]:
    with _lock:
        x, y = _state["x"], _state["y"]
    if x is None or y is None:
        return None
    return int(x), int(y)


def is_visible() -> bool:
    with _lock:
        return bool(_state["visible"])


def draw_on(img: Image.Image) -> None:
    """Нарисовать стрелку курсора агента прямо на кадре (RGB PIL.Image, in place).

    Используется видеопотоком (LiveScreen) и разовым снимком (capture_screen),
    чтобы модель видела свой курсор на каждом кадре.
    """
    try:
        with _lock:
            if not _state["visible"]:
                return
            x, y = _state["x"], _state["y"]
        if x is None or y is None:
            return
        w, h = img.size
        x, y = int(x), int(y)
        if x < -60 or y < -60 or x > w + 60 or y > h + 60:
            return
        s = max(1.0, min(2.2, float(h) / 960.0))
        d = ImageDraw.Draw(img)
        # тень-подложка (тёмно-зелёная)
        d.polygon(arrow_points(x + 2.0 * s, y + 2.0 * s, s), fill=_CUR_SHADOW)
        # сама стрелка (фирменный зелёный Сбера) с белой окантовкой
        pts = arrow_points(x, y, s)
        d.polygon(pts, fill=_CUR_FILL)
        d.line(pts + [pts[0]], fill=_CUR_EDGE, width=max(1, int(round(1.6 * s))))
        # светлая точка на острие
        r = max(1.5, 2.2 * s)
        d.ellipse((x - r, y - r, x + r, y + r), fill=_CUR_CORE, outline=_CUR_CORE_EDGE)
    except Exception:
        pass

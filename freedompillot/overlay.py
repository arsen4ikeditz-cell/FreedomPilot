from __future__ import annotations

import math
import tkinter as tk
import tkinter.font as tkfont
from typing import Any, Callable, Optional

from .agent_cursor import arrow_points
from .screen import exclude_from_capture, make_click_through, make_tool_window

MAGIC = "#ff00ff"
# Стиль ГигаЧат (Сбер): тёмные карточки, ярко-зелёный акцент #3B82F6, светлый текст.
PANEL_BG = "#111827"
PANEL_BORDER = "#3B82F6"
TEXT = "#F1F5F9"
MUTED = "#8B9BB4"
ACCENT = "#3B82F6"
ACCENT_DARK = "#1D4ED8"
ORANGE = "#F5A623"
WARN = "#F5A623"
PANEL_FIELD = "#1E293B"


# ---------------------------------------------------------------------------
# Drawing helpers (shared with the main UI)
# ---------------------------------------------------------------------------

def blend_hex(color_a: str, color_b: str, t: float) -> str:
    """Linear blend between two #rrggbb colors. t=0 → a, t=1 → b."""
    t = max(0.0, min(1.0, float(t)))
    a = color_a.lstrip("#")
    b = color_b.lstrip("#")
    try:
        ra, ga, ba = int(a[0:2], 16), int(a[2:4], 16), int(a[4:6], 16)
        rb, gb, bb = int(b[0:2], 16), int(b[2:4], 16), int(b[4:6], 16)
    except Exception:
        return color_a
    r = int(round(ra + (rb - ra) * t))
    g = int(round(ga + (gb - ga) * t))
    bl = int(round(ba + (bb - ba) * t))
    return f"#{r:02x}{g:02x}{bl:02x}"


def rr_points(x0: float, y0: float, x1: float, y1: float, r: float, steps: int = 6) -> list[float]:
    """Polygon points for a rounded rectangle."""
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    pts: list[float] = []
    corners = (
        (x1 - r, y0 + r, -90.0),
        (x1 - r, y1 - r, 0.0),
        (x0 + r, y1 - r, 90.0),
        (x0 + r, y0 + r, 180.0),
    )
    for cx, cy, start in corners:
        for i in range(steps + 1):
            ang = math.radians(start + 90.0 * i / steps)
            pts.append(cx + r * math.cos(ang))
            pts.append(cy + r * math.sin(ang))
    return pts


def round_rect(canvas: tk.Canvas, x0: float, y0: float, x1: float, y1: float, r: float, **kwargs: Any) -> int:
    return canvas.create_polygon(rr_points(x0, y0, x1, y1, r), smooth=False, **kwargs)


class _RectButton:
    """Small canvas-drawn button (used by the annotation overlay if needed)."""

    def __init__(self, canvas: tk.Canvas, x: float, y: float, w: float, h: float, text: str, command: Callable[[], None]):
        self.canvas = canvas
        self.text = text
        self.command = command
        self.tag = f"btn_{id(self)}"
        self.x, self.y, self.w, self.h = x, y, w, h
        self.bg = canvas.create_polygon(
            rr_points(x - w / 2, y - h / 2, x + w / 2, y + h / 2, h / 2),
            fill=PANEL_FIELD, outline=ACCENT, width=1.5, tags=(self.tag,),
        )
        self.label = canvas.create_text(x, y, text=text, fill=TEXT, font=("Segoe UI", 10, "bold"), tags=(self.tag,))
        canvas.tag_bind(self.tag, "<Button-1>", lambda _e: self.command())


# ---------------------------------------------------------------------------
# Full-screen transparent annotation overlay
# ---------------------------------------------------------------------------

class AnnotationOverlay:
    """Click-through transparent window on top of everything that draws target rings,
    drag arrows and labels, similar to the FreedomPillot overlay."""

    def __init__(self, root: tk.Tk, screen_w: int, screen_h: int) -> None:
        self.root = root
        self.sw = int(screen_w)
        self.sh = int(screen_h)
        self.scale = max(0.75, min(2.0, self.sw / 1920.0))
        self._seq = 0
        self._jobs: list[str] = []
        self._label_jobs: list[str] = []
        self._alive = True
        try:
            self._chip_font = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        except Exception:
            self._chip_font = None  # type: ignore[assignment]

        top = tk.Toplevel(root)
        top.withdraw()
        top.overrideredirect(True)
        top.configure(bg=MAGIC)
        try:
            top.attributes("-transparentcolor", MAGIC)
        except Exception:
            pass
        top.attributes("-topmost", True)
        top.geometry(f"{self.sw}x{self.sh}+0+0")
        self.top = top
        self.canvas = tk.Canvas(
            top, width=self.sw, height=self.sh, bg=MAGIC, highlightthickness=0, bd=0,
        )
        self.canvas.pack(fill="both", expand=True)
        top.update_idletasks()
        make_click_through(top)
        exclude_from_capture(top)
        top.deiconify()
        top.update_idletasks()
        # Re-apply styles after mapping (Tk may reset ex-styles on deiconify).
        make_click_through(top)
        exclude_from_capture(top)
        self.lift()

    # ------------------------------------------------------------------ jobs
    def _after(self, ms: int, fn: Callable[[], None], gen: Optional[int] = None) -> str:
        if not self._alive:
            return ""
        if gen is not None and gen != self._seq:
            return ""

        def _run() -> None:
            if not self._alive:
                return
            if gen is not None and gen != self._seq:
                return
            try:
                fn()
            except tk.TclError:
                pass

        jid = self.root.after(ms, _run)
        self._jobs.append(jid)
        return jid

    def _cancel_jobs(self) -> None:
        for jid in self._jobs:
            try:
                self.root.after_cancel(jid)
            except Exception:
                pass
        self._jobs.clear()

    def lift(self) -> None:
        if not self._alive:
            return
        try:
            self.top.attributes("-topmost", True)
            self.top.lift()
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ public
    def clear(self) -> None:
        self._seq += 1
        self._cancel_jobs()
        if not self._alive:
            return
        try:
            self.canvas.delete("anno")
            self.canvas.delete("anno_anim")
        except tk.TclError:
            pass

    def destroy(self) -> None:
        self._alive = False
        self._cancel_jobs()
        try:
            self.top.destroy()
        except Exception:
            pass

    def annotate(self, data: dict[str, Any]) -> None:
        if not self._alive:
            return
        self.clear()
        gen = self._seq
        kind = str(data.get("kind", "")).lower()
        s = self.scale
        label = str(data.get("label") or "")

        if kind in {"click", "move"}:
            if data.get("x") is None or data.get("y") is None:
                return
            x, y = self._clamp(data.get("x"), data.get("y"))
            if kind == "click":
                self._draw_target(x, y, s, pulse=True, gen=gen)
                self._chip(x, y, self._with_coords(label or "Клик", x, y), ACCENT, s, above=True)
            else:
                self._draw_crosshair(x, y, s)
                self._chip(x, y, self._with_coords(label or "Курсор", x, y), ACCENT, s, above=True)
            self._schedule_fade(gen, 2600)

        elif kind == "drag":
            if any(data.get(k) is None for k in ("x", "y", "to_x", "to_y")):
                return
            x1, y1 = self._clamp(data.get("x"), data.get("y"))
            x2, y2 = self._clamp(data.get("to_x"), data.get("to_y"))
            self._draw_drag(x1, y1, x2, y2, s, gen)
            self._chip(x1, y1, f"{(label or 'Перетаскивание')}  ({x1}, {y1}) → ({x2}, {y2})", ACCENT, s, above=True)
            self._schedule_fade(gen, 2800)

        elif kind == "scroll":
            if data.get("x") is None or data.get("y") is None:
                return
            x, y = self._clamp(data.get("x"), data.get("y"))
            down = "вниз" in label.lower()
            self._draw_scroll(x, y, s, down)
            self._chip(x, y, self._with_coords(label or "Прокрутка", x, y), ACCENT, s, above=True)
            self._schedule_fade(gen, 2200)

        # key / app kinds: the caption bar already describes them; no screen clutter

    # ------------------------------------------------------------------ internals
    def _clamp(self, x: Any, y: Any) -> tuple[int, int]:
        try:
            ix = int(round(float(x)))
            iy = int(round(float(y)))
        except Exception:
            ix, iy = 0, 0
        return max(0, min(self.sw - 1, ix)), max(0, min(self.sh - 1, iy))

    @staticmethod
    def _with_coords(label: str, x: int, y: int) -> str:
        return f"{label} · ({x}, {y})"

    def _schedule_fade(self, gen: int, ms: int) -> None:
        def _fade() -> None:
            if gen == self._seq:
                self.clear()

        self._after(ms, _fade, gen)

    def _draw_target(self, x: int, y: int, s: float, pulse: bool, gen: int) -> None:
        c = self.canvas
        r = 17.0 * s
        # outer soft ring (тёмно-зелёный Сбера)
        c.create_oval(x - r - 5 * s, y - r - 5 * s, x + r + 5 * s, y + r + 5 * s,
                      outline=ACCENT_DARK, width=max(1, int(round(2 * s))), tags=("anno",))
        # main ring (фирменный зелёный)
        c.create_oval(x - r, y - r, x + r, y + r, outline=ACCENT, width=max(2, int(round(2.5 * s))), tags=("anno",))
        # center dot
        d = 3.6 * s
        c.create_oval(x - d, y - d, x + d, y + d, fill="#FFFFFF", outline="", tags=("anno",))
        # small tick marks
        L = 9.0 * s
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c.create_line(x + dx * (r + 2 * s), y + dy * (r + 2 * s), x + dx * (r + L + 2 * s), y + dy * (r + L + 2 * s),
                          fill=ACCENT_DARK, width=max(1, int(round(2 * s))), tags=("anno",))
        if pulse:
            self._pulse_step(gen, x, y, 0, s)

    def _pulse_step(self, gen: int, x: int, y: int, step: int, s: float, total: int = 14) -> None:
        if gen != self._seq or not self._alive:
            return
        c = self.canvas
        c.delete("anno_anim")
        t = step / float(total)
        r = (14.0 + t * 54.0) * s
        color = blend_hex("#93C5FD", "#1D4ED8", t ** 0.8)
        width = max(1, int(round(4.0 * (1.0 - t) + 0.6)))
        c.create_oval(x - r, y - r, x + r, y + r, outline=color, width=width, tags=("anno", "anno_anim"))
        if step < total:
            self._after(28, lambda step=step + 1: self._pulse_step(gen, x, y, step, s, total), gen)
        else:
            c.delete("anno_anim")

    def _draw_crosshair(self, x: int, y: int, s: float) -> None:
        c = self.canvas
        r = 13.0 * s
        c.create_oval(x - r, y - r, x + r, y + r, outline=ACCENT, width=max(1, int(round(2 * s))), tags=("anno",))
        c.create_oval(x - 4 * s, y - 4 * s, x + 4 * s, y + 4 * s, outline="#93C5FD", width=max(1, int(round(1.5 * s))), tags=("anno",))
        c.create_oval(x - 2 * s, y - 2 * s, x + 2 * s, y + 2 * s, fill=ACCENT_DARK, outline="", tags=("anno",))

    def _draw_drag(self, x1: int, y1: int, x2: int, y2: int, s: float, gen: int) -> None:
        c = self.canvas
        c.create_line(x1, y1, x2, y2, fill="#1E3A8A", width=max(4, int(round(8 * s))), capstyle=tk.ROUND, tags=("anno",))
        c.create_line(x1, y1, x2, y2, fill=ACCENT, width=max(2, int(round(3 * s))), capstyle=tk.ROUND, tags=("anno",))
        # arrow head
        c.create_line(x1, y1, x2, y2, fill=ACCENT_DARK, width=max(2, int(round(3 * s))), arrow="last",
                      arrowshape=(int(18 * s), int(22 * s), int(8 * s)), capstyle=tk.ROUND, tags=("anno",))
        r = 12.0 * s
        c.create_oval(x1 - r, y1 - r, x1 + r, y1 + r, outline=ACCENT_DARK, width=max(2, int(round(2.5 * s))), tags=("anno",))
        d = 3.2 * s
        c.create_oval(x1 - d, y1 - d, x1 + d, y1 + d, fill="#FFFFFF", outline="", tags=("anno",))
        self._pulse_step(gen, x1, y1, 0, s, total=12)

    def _draw_scroll(self, x: int, y: int, s: float, down: bool) -> None:
        c = self.canvas
        r = 16.0 * s
        c.create_oval(x - r - 4 * s, y - r - 4 * s, x + r + 4 * s, y + r + 4 * s,
                      outline=ACCENT_DARK, width=max(1, int(round(2 * s))), tags=("anno",))
        c.create_oval(x - r, y - r, x + r, y + r, outline=ACCENT, width=max(2, int(round(2.5 * s))), tags=("anno",))
        L = 8.5 * s
        if down:
            c.create_line(x, y - L, x, y + L, fill=ACCENT, width=max(2, int(round(2.5 * s))), arrow="last",
                          arrowshape=(int(10 * s), int(12 * s), int(5 * s)), tags=("anno",))
        else:
            c.create_line(x, y + L, x, y - L, fill=ACCENT, width=max(2, int(round(2.5 * s))), arrow="last",
                          arrowshape=(int(10 * s), int(12 * s), int(5 * s)), tags=("anno",))

    def _chip(self, x: int, y: int, text: str, color: str, s: float, above: bool = True) -> None:
        c = self.canvas
        font = ("Segoe UI", 10, "bold")
        try:
            tw = int(self._chip_font.measure(text))
        except Exception:
            tw = len(text) * 7
        w = tw + int(22 * s)
        h = int(28 * s)
        pad = int(22 * s)
        lx = x + pad
        if lx + w > self.sw - 8:
            lx = x - pad - w
        lx = max(6, min(self.sw - w - 6, lx))
        ly = (y - h - int(16 * s)) if above else (y + int(16 * s))
        if ly < 8:
            ly = y + int(16 * s)
        if ly + h > self.sh - 8:
            ly = self.sh - h - 8
        round_rect(c, lx, ly, lx + w, ly + h, h / 2.0, fill=PANEL_BG, outline=color, width=1.5, tags=("anno",))
        # small colored dot
        dcx, dcy, dr = lx + int(11 * s), ly + h / 2.0, max(2.5, 3.2 * s)
        c.create_oval(dcx - dr, dcy - dr, dcx + dr, dcy + dr, fill=color, outline="", tags=("anno",))
        c.create_text(lx + int(20 * s), ly + h / 2.0, text=text, fill=TEXT, font=font, anchor="w", tags=("anno",))


# ---------------------------------------------------------------------------
# Own (separate) cursor of the agent
# ---------------------------------------------------------------------------

class AgentCursorOverlay:
    """Отдельный курсор агента поверх всех окон.

    Голубая стрелка с белой точкой на острие. Это НЕ системный курсор: мышь
    пользователя не двигается. Положение берётся из freedompillot.agent_cursor (туда
    пишут инструменты мыши), этот оверлей рисует стрелку на экране, а
    live_screen/ capture_screen впечатывают её в кадры, которые видит модель.
    Окно прозрачно для кликов и исключено из захвата экрана.
    """

    def __init__(self, root: tk.Tk, screen_w: int, screen_h: int) -> None:
        self.root = root
        self.sw = int(screen_w)
        self.sh = int(screen_h)
        self.scale = max(1.0, min(2.2, self.sh / 960.0))
        self._alive = True
        self._pulse_jobs: list[str] = []
        self._pulse_gen = 0
        self.pos: Optional[tuple[int, int]] = None

        top = tk.Toplevel(root)
        top.withdraw()
        top.overrideredirect(True)
        top.configure(bg=MAGIC)
        try:
            top.attributes("-transparentcolor", MAGIC)
        except Exception:
            pass
        top.attributes("-topmost", True)
        top.geometry(f"{self.sw}x{self.sh}+0+0")
        self.top = top
        self.canvas = tk.Canvas(
            top, width=self.sw, height=self.sh, bg=MAGIC, highlightthickness=0, bd=0,
        )
        self.canvas.pack(fill="both", expand=True)
        top.update_idletasks()
        make_click_through(top)
        exclude_from_capture(top)
        make_tool_window(top)
        top.deiconify()
        top.update_idletasks()
        make_click_through(top)
        exclude_from_capture(top)
        make_tool_window(top)
        self.lift()

    # ------------------------------------------------------------------ helpers
    def _after(self, ms: int, fn: Callable[[], None], gen: Optional[int] = None) -> str:
        if not self._alive:
            return ""

        def _run() -> None:
            if not self._alive:
                return
            if gen is not None and gen != self._pulse_gen:
                return
            try:
                fn()
            except tk.TclError:
                pass

        jid = self.root.after(ms, _run)
        if gen is not None:
            self._pulse_jobs.append(jid)
        return jid

    def _cancel_pulses(self) -> None:
        self._pulse_gen += 1
        for jid in self._pulse_jobs:
            try:
                self.root.after_cancel(jid)
            except Exception:
                pass
        self._pulse_jobs.clear()
        if not self._alive:
            return
        try:
            self.canvas.delete("apulse")
        except tk.TclError:
            pass

    def _clamp(self, x: Any, y: Any) -> tuple[int, int]:
        try:
            ix = int(round(float(x)))
            iy = int(round(float(y)))
        except Exception:
            ix, iy = 0, 0
        return max(0, min(self.sw - 1, ix)), max(0, min(self.sh - 1, iy))

    # ------------------------------------------------------------------ public
    def lift(self) -> None:
        if not self._alive:
            return
        try:
            self.top.attributes("-topmost", True)
            self.top.lift()
        except tk.TclError:
            pass

    def move_to(self, x: Any, y: Any) -> None:
        if not self._alive:
            return
        x, y = self._clamp(x, y)
        self.pos = (x, y)
        try:
            self._draw_arrow(x, y)
            self.lift()
        except tk.TclError:
            pass

    def click(self, x: Any, y: Any, button: str = "left") -> None:
        if not self._alive:
            return
        self.move_to(x, y)
        if self.pos is None:
            return
        cx, cy = self.pos
        color = ORANGE if str(button or "left").lower() == "right" else ACCENT
        self._cancel_pulses()
        gen = self._pulse_gen
        self._pulse_step(gen, cx, cy, 0, color)

    def hide(self) -> None:
        self._cancel_pulses()
        self.pos = None
        if not self._alive:
            return
        try:
            self.canvas.delete("acursor")
        except tk.TclError:
            pass

    def destroy(self) -> None:
        self._alive = False
        self._cancel_pulses()
        try:
            self.top.destroy()
        except Exception:
            pass

    # ------------------------------------------------------------------ drawing
    def _draw_arrow(self, x: int, y: int) -> None:
        c = self.canvas
        s = self.scale
        c.delete("acursor")
        # тень-подложка (тёмно-зелёная)
        c.create_polygon(arrow_points(x + 2.0 * s, y + 2.0 * s, s), fill="#1E3A8A", outline="",
                         tags=("acursor",))
        # сама стрелка (фирменный зелёный Сбера) с белой окантовкой
        pts = arrow_points(x, y, s)
        flat: list[float] = []
        for px, py in pts:
            flat.extend((px, py))
        flat.extend((pts[0][0], pts[0][1]))
        c.create_polygon(pts, fill=ACCENT, outline="#FFFFFF", width=max(1, int(round(1.6 * s))),
                         tags=("acursor",))
        c.create_line(flat, fill="#FFFFFF", width=max(1, int(round(1.6 * s))), tags=("acursor",))
        # светлая точка на острие
        r = max(1.5, 2.2 * s)
        c.create_oval(x - r, y - r, x + r, y + r, fill="#FFFFFF", outline=ACCENT_DARK,
                      tags=("acursor",))

    def _pulse_step(self, gen: int, x: int, y: int, step: int, color: str, total: int = 12) -> None:
        if gen != self._pulse_gen or not self._alive:
            return
        c = self.canvas
        try:
            c.delete("apulse")
            t = step / float(total)
            r = (10.0 + t * 26.0) * self.scale
            width = max(1, int(round(3.0 * (1.0 - t) + 0.8)))
            c.create_oval(x - r, y - r, x + r, y + r, outline=color, width=width,
                          tags=("apulse",))
        except tk.TclError:
            return
        if step < total:
            self._after(28, lambda: self._pulse_step(gen, x, y, step + 1, color, total), gen)
        else:
            try:
                c.delete("apulse")
            except tk.TclError:
                pass

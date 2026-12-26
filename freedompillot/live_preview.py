from __future__ import annotations

import time
import tkinter as tk
import tkinter.font as tkfont
from typing import Any, Optional

from PIL import Image, ImageTk

from .screen import exclude_from_capture, make_tool_window

# Оформление в стиле ГигаЧат (Сбер): тёмная карточка, ярко-зелёный акцент #3B82F6, светлый текст.
BG = "#111827"
BORDER = "#273244"
SCREEN_BG = "#050810"
ACCENT = "#3B82F6"
GREEN = "#3B82F6"
ORANGE = "#F5A623"
MUTED = "#8B9BB4"

PW = 320
BORDER_W = 1
PAD_X = 8
TOP_PAD = 6
HEADER_H = 24
GAP = 4
IMG_W = PW - 2 * BORDER_W - 2 * PAD_X
IMG_H = int(round(IMG_W * 9 / 16))
FOOTER_H = 20
BOTTOM_PAD = 6
PH = 2 * BORDER_W + TOP_PAD + HEADER_H + GAP + IMG_H + GAP + FOOTER_H + BOTTOM_PAD


class LivePreview:
    """Small always-on-top panel: live thumbnail of what FreedomPillot sees + stream stats.

    Excluded from screen capture so the agent never sees its own preview.
    Draggable; follows the main bar unless the user moved it manually.
    """

    def __init__(self, master: tk.Misc, screen_w: int, screen_h: int) -> None:
        self.master = master
        self.sw = int(screen_w)
        self.sh = int(screen_h)
        self.visible = False
        self._custom_pos: Optional[tuple[int, int]] = None
        self._drag_off: Optional[tuple[int, int]] = None
        self._anchor_last: Optional[tuple[int, int]] = None
        self._last_seq = -1
        self._photo: Optional[ImageTk.PhotoImage] = None

        top = tk.Toplevel(master)
        top.withdraw()
        top.overrideredirect(True)
        try:
            top.attributes("-topmost", True)
        except Exception:
            pass
        top.configure(bg=BG)
        self.top = top

        outer = tk.Frame(top, bg=BG, highlightbackground=BORDER, highlightcolor=BORDER,
                         highlightthickness=BORDER_W, bd=0)
        outer.pack(fill="both", expand=True)
        self.outer = outer

        self.f_title = tkfont.Font(family="Segoe UI", size=9, weight="bold")
        self.f_small = tkfont.Font(family="Segoe UI", size=8)
        self.f_badge = tkfont.Font(family="Segoe UI", size=9, weight="bold")

        header = tk.Frame(outer, bg=BG, height=HEADER_H)
        header.pack(fill="x", padx=PAD_X, pady=(TOP_PAD, GAP))
        header.pack_propagate(False)
        self.title_lbl = tk.Label(header, text="ЭКРАН · РЕАЛЬНОЕ ВРЕМЯ", font=self.f_title,
                                  fg=ACCENT, bg=BG, anchor="w")
        self.title_lbl.pack(side="left", fill="y")
        self.badge_lbl = tk.Label(header, text="● LIVE", font=self.f_badge, fg=GREEN, bg=BG, anchor="e")
        self.badge_lbl.pack(side="right", fill="y")

        self.img_wrap = tk.Frame(outer, bg=SCREEN_BG, height=IMG_H, width=IMG_W, bd=0,
                                 highlightthickness=0)
        self.img_wrap.pack(padx=PAD_X)
        self.img_wrap.pack_propagate(False)
        self.img_lbl = tk.Label(self.img_wrap, bg=SCREEN_BG, bd=0)
        self.img_lbl.pack(fill="both", expand=True)

        footer = tk.Frame(outer, bg=BG, height=FOOTER_H)
        footer.pack(fill="x", padx=PAD_X, pady=(GAP, BOTTOM_PAD))
        footer.pack_propagate(False)
        self.left_lbl = tk.Label(footer, text="запуск потока…", font=self.f_small, fg=MUTED, bg=BG, anchor="w")
        self.left_lbl.pack(side="left", fill="y")
        self.right_lbl = tk.Label(footer, text="", font=self.f_small, fg=MUTED, bg=BG, anchor="e")
        self.right_lbl.pack(side="right", fill="y")

        # drag anywhere on the panel
        for w in (outer, header, self.title_lbl, self.badge_lbl, self.img_wrap, self.img_lbl,
                  footer, self.left_lbl, self.right_lbl):
            w.bind("<ButtonPress-1>", self._on_press)
            w.bind("<B1-Motion>", self._on_drag)

        top.update_idletasks()
        try:
            exclude_from_capture(top)
            make_tool_window(top)
        except Exception:
            pass

    # ---------------------------------------------------------------- geometry
    def _clamp(self, x: int, y: int) -> tuple[int, int]:
        x = max(2, min(self.sw - PW - 2, int(x)))
        y = max(2, min(self.sh - PH - 2, int(y)))
        return x, y

    def _anchor_xy(self) -> tuple[int, int]:
        try:
            ax = int(self.master.winfo_rootx())
            ay = int(self.master.winfo_rooty())
            aw = int(self.master.winfo_width())
            if aw <= 1:
                aw = int(self.master.winfo_reqwidth())
            return ax + aw - PW - 4, ay - PH - 8
        except Exception:
            return self.sw - PW - 12, self.sh - PH - 120

    def _position(self) -> None:
        if self._custom_pos is not None:
            x, y = self._custom_pos
        else:
            x, y = self._anchor_xy()
        x, y = self._clamp(x, y)
        try:
            self.top.geometry(f"{PW}x{PH}+{x}+{y}")
        except Exception:
            pass

    def _on_press(self, event: Any) -> None:
        try:
            self._drag_off = (int(event.x_root) - self.top.winfo_x(), int(event.y_root) - self.top.winfo_y())
        except Exception:
            self._drag_off = None

    def _on_drag(self, event: Any) -> None:
        if not self._drag_off or not self.visible:
            return
        try:
            nx = int(event.x_root) - self._drag_off[0]
            ny = int(event.y_root) - self._drag_off[1]
            self._custom_pos = self._clamp(nx, ny)
            self.top.geometry(f"{PW}x{PH}+{self._custom_pos[0]}+{self._custom_pos[1]}")
        except Exception:
            pass

    # ---------------------------------------------------------------- visibility
    def show(self) -> None:
        if self.visible:
            return
        self._position()
        try:
            self.top.deiconify()
            self.top.lift()
            self.visible = True
            self.top.update_idletasks()
            exclude_from_capture(self.top)
            make_tool_window(self.top)
            self.top.lift()
        except Exception as e:
            print(f"[FreedomPillot] Не удалось показать окно живого экрана: {e}")
            self.visible = False

    def hide(self) -> None:
        if not self.visible:
            return
        try:
            self.top.withdraw()
        except Exception:
            pass
        self.visible = False

    def destroy(self) -> None:
        try:
            self.top.destroy()
        except Exception:
            pass
        self.visible = False

    # ---------------------------------------------------------------- frame update
    def update_frame(
        self,
        img: Optional[Image.Image],
        stats: dict[str, Any],
        observe: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.visible:
            return
        stats = stats or {}
        seq = stats.get("seq")

        # follow the anchor bar when the user drags it (unless the preview was moved manually)
        if self._custom_pos is None:
            try:
                axy: Optional[tuple[int, int]] = (int(self.master.winfo_rootx()), int(self.master.winfo_rooty()))
            except Exception:
                axy = None
            if axy is not None and axy != self._anchor_last:
                self._anchor_last = axy
                self._position()

        if img is not None and seq != self._last_seq:
            try:
                frame = self._fit(img)
                photo = ImageTk.PhotoImage(frame)
                self.img_lbl.configure(image=photo)
                self._photo = photo
                self._last_seq = seq
            except Exception as e:
                print(f"[FreedomPillot] Окно живого экрана: {e}")

        age = float(stats.get("age") or 0.0)
        fps = float(stats.get("fps_measured") or stats.get("fps") or 0.0)
        alive = bool(stats.get("alive", True))
        err = str(stats.get("error") or "")
        change = float(stats.get("change_score") or 0.0)
        if err:
            left = f"нет захвата: {err[:48]}"
            fresh = False
        else:
            left = f"{fps:.1f} кадр/с · кадр {age * 1000:.0f} мс назад"
            fresh = alive and age <= 1.2
        right = f"Δ {change:.1f} · изм. {int(stats.get('significant_changes') or 0)}"
        if observe and observe.get("seq") == seq:
            right = f"шаг {observe.get('step', '?')} · Δ {change:.1f}"
        self.badge_lbl.configure(text="● LIVE" if fresh else "● ПАУЗА", fg=GREEN if fresh else ORANGE)
        self.left_lbl.configure(text=left, fg=MUTED if fresh else ORANGE)
        self.right_lbl.configure(text=right)

    @staticmethod
    def _fit(img: Image.Image) -> Image.Image:
        frame = Image.new("RGB", (IMG_W, IMG_H), (5, 8, 7))
        try:
            thumb = img.convert("RGB")
        except Exception:
            return frame
        scale = min(IMG_W / max(1, thumb.width), IMG_H / max(1, thumb.height))
        nw = max(1, int(round(thumb.width * scale)))
        nh = max(1, int(round(thumb.height * scale)))
        if (nw, nh) != thumb.size:
            thumb = thumb.resize((nw, nh), Image.BILINEAR)
        frame.paste(thumb, ((IMG_W - nw) // 2, (IMG_H - nh) // 2))
        return frame

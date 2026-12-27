from __future__ import annotations

import math
import os
import queue
import re
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from typing import Any, Optional

from .config import (
    CLOUD_PRESETS,
    CONFIG,
    apply_cloud_config,
    apply_local_brain,
    cloud_preset,
    normalize_cloud_provider,
    normalize_vision_provider,
    save_settings,
)
from .live_preview import LivePreview
from .live_screen import LiveScreen
from .llm import (
    LLMError,
    active_brain_model,
    active_brain_provider,
    brain_status_line,
    cloud_setup_hint,
    detect_provider_for_model,
    has_cloud_key,
    is_cloud_vision_name,
    is_local_ollama_name,
    resolve_vision_model,
)
from .overlay import (
    ACCENT as ANN_ACCENT,
    MAGIC,
    ORANGE as ANN_ORANGE,
    blend_hex,
    round_rect,
    rr_points,
)
from .memory import (
    add_fact,
    add_rule,
    clear_memory,
    delete_rule,
    get_facts,
    get_rules,
    remove_fact,
)
from . import agent_cursor as agent_cursor_state
from .overlay import AgentCursorOverlay, AnnotationOverlay
from .screen import enable_dpi_awareness, exclude_from_capture, set_click_through
from .skydive_agent import SkydiveAgent, TaskCancelled
from .tts import TTS

# ---------------------------------------------------------------------------
# Palette / geometry (логические пиксели 96 DPI; окно ставится на основной экран)
# Оформление в стиле ГигаЧат (Сбер): тёмный графит с зелёным свечением,
# ярко-зелёные акценты #3B82F6, светлый текст, тёмные карточки и скругления.
# ---------------------------------------------------------------------------
BG = "#0B1120"            # почти чёрный фон с зеленоватым оттенком
BAR_BG = "#111827"        # тёмная карточка панели
BAR_BORDER = "#273244"    # тонкая рамка карточки
BAR_SHADOW = "#050810"    # тень/кант панели
FIELD_BG = "#1E293B"      # тёмное поле ввода (как в ГигаЧат)
FIELD_BORDER = "#2A3648"
TEXT = "#F1F5F9"          # светлый текст
MUTED = "#8B9BB4"         # вторичный серо-зелёный текст
DIM = "#56657F"           # отключённые элементы
ACCENT = "#3B82F6"        # ярко-зелёный акцент ГигаЧат (Сбер)
ACCENT_DARK = "#1D4ED8"   # тёмно-зелёный (нажатие/контур)
ACCENT_DEEP = "#16213A"   # тёмно-зелёная подложка
ORANGE = "#F5A623"        # предупреждение/слушание
ORANGE_DEEP = "#33270F"
VIOLET = "#38BDF8"        # «думает» — бирюзово-зелёный
VIOLET_DEEP = "#0F1F3D"
GREEN = "#3B82F6"
GREEN_DEEP = "#16213A"
GREEN_DARK = "#1D4ED8"
RED = "#F87171"
RED_DEEP = "#3A1618"
RED_DARK = "#B91C1C"
BUBBLE_BG = "#111827"
BUBBLE_BORDER = "#273244"
BUBBLE_BORDER_HI = "#2B4C7E"
BUBBLE_CONFIRM = "#7A5A22"
BUBBLE_ERROR = "#7F2A2E"
SHADOW = "#050810"        # тень карточек/панели
SELECT_BG = "#1E3A8A"     # выделение текста в поле ввода

W, H = 940, 290
BAR_X = 6
BAR_H = 64
BAR_Y1 = H - 6
BAR_Y0 = BAR_Y1 - BAR_H
CY = BAR_Y0 + BAR_H // 2
BUBBLE_X0, BUBBLE_X1 = 14, W - 14
BUBBLE_BOTTOM = BAR_Y0 - 8
BUBBLE_TOP_MIN = 6
BUBBLE_PAD = 18
BUBBLE_WRAP = (BUBBLE_X1 - BUBBLE_X0) - BUBBLE_PAD * 2

ORB_CX, ORB_CY = 48, CY
FIELD_X0, FIELD_X1 = 86, 698
FIELD_Y0, FIELD_Y1 = CY - 20, CY + 20
DIVIDER_X = 708
BTN_SEND = (734, CY)
BTN_MIC = (786, CY)
BTN_STOP = (838, CY)
BTN_SETTINGS = (886, CY)
BTN_CLOSE = (918, CY)

ICON_FONT = "Segoe Fluent Icons"
ICON_MIC = "\uE720"
ICON_STOP = "\uE71A"
ICON_SEND = "\uE724"
ICON_SETTINGS = "\uE713"
ICON_CLOSE = "\uE8BB"

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
LOGO_ICO = os.path.join(ASSETS_DIR, "logo.ico")
LOGO_PNG = os.path.join(ASSETS_DIR, "logo.png")
LOGO_ORB_PNG = os.path.join(ASSETS_DIR, "logo_orb.png")
LOGO_APP_PNG = os.path.join(ASSETS_DIR, "logo_app.png")

PLACEHOLDER = "Спросите FreedomPilot…  (Ctrl+Space — голос)"
PLACEHOLDER_VOICE = "Только голосовой ввод — нажмите Ctrl+Space и говорите"

AUTO_HIDE: dict[str, float] = {
    "assistant": 18.0,
    "info": 8.0,
    "error": 12.0,
    "user": 4.0,
}

STATE_COLORS = {
    "idle": ACCENT,
    "listening": ORANGE,
    "thinking": VIOLET,
    "acting": GREEN,
    "speaking": ACCENT,
    "confirm": ORANGE,
    "error": RED,
}


# ---------------------------------------------------------------------------
# Task record (one agent run; isolated so a stopped task can never act again)
# ---------------------------------------------------------------------------
class _Task:
    __slots__ = ("epoch", "goal", "cancel", "confirm_event", "confirm_result")

    def __init__(self, epoch: int, goal: str) -> None:
        self.epoch = epoch
        self.goal = goal
        self.cancel = threading.Event()
        self.confirm_event = threading.Event()
        self.confirm_result = False


class SkydiveUI:
    """Compact always-on-top FreedomPilot overlay: orb + input pill + captions."""

    def __init__(self, *, model: Optional[str] = None, provider: Optional[str] = None) -> None:
        self.override_model = (model or "").strip() or None
        self.override_provider = (provider or "").strip().lower() or None

        self.events: "queue.Queue[tuple[Optional[int], str, dict[str, Any]]]" = queue.Queue()
        self._alive = True
        self._tick_job: Optional[str] = None
        self._greet_job: Optional[str] = None
        self._state_reset_job: Optional[str] = None

        self.state = "idle"
        self.phase = 0.0
        self.level = 0.0
        self.level_smooth = 0.0
        self._last_anim = 0.0

        # task management
        self.task_seq = 0
        self.current_task: Optional[_Task] = None
        self.confirm_task: Optional[_Task] = None
        self.confirm_data: Optional[dict[str, Any]] = None
        self.pending: list[str] = []
        self._work: Optional[dict[str, Any]] = None
        # история диалога (как в чате) — передаётся на этап размышления для контекста
        self.chat_history: list[dict[str, str]] = []

        # voice
        self.listening = False
        self.voice_seq = 0
        self.listener_stop: Optional[threading.Event] = None
        self._stt = None
        self._stt_lock = threading.Lock()

        # bubble
        self.bubble: Optional[dict[str, Any]] = None
        self._bubble_updated = 0.0

        # entries / misc
        self._last_esc = 0.0
        self._anim_frame = 0
        self._obs_token = 0
        self.vision_info: dict[str, Any] = {}
        # последнее окно другого процесса, которое было в фокусе (чтобы возвращать ему фокус)
        self._last_foreign_hwnd = 0
        try:
            # ещё до показа панели запоминаем окно, активное у пользователя
            import ctypes

            _u = ctypes.windll.user32
            _h = int(_u.GetForegroundWindow() or 0)
            if _h:
                _pid = ctypes.c_ulong(0)
                _u.GetWindowThreadProcessId(ctypes.c_void_p(_h), ctypes.byref(_pid))
                if int(_pid.value) and int(_pid.value) != os.getpid():
                    self._last_foreign_hwnd = _h
        except Exception:
            pass

        # настройки: «только голосовой ввод» (текстовое поле отключено)
        self.voice_only = bool(getattr(CONFIG, "voice_only", False))
        self._logo_orb = None
        self._logo_icon = None
        self._settings_win: Optional[tk.Toplevel] = None

        # ---------------- Tk root
        enable_dpi_awareness()
        self.root = tk.Tk()
        self.root.title(CONFIG.name)
        self.root.overrideredirect(True)
        try:
            self.root.attributes("-topmost", True)
            self.root.configure(bg=MAGIC)
            self.root.attributes("-transparentcolor", MAGIC)
        except Exception:
            self.root.configure(bg=BG)
        self.sw = self.root.winfo_screenwidth()
        self.sh = self.root.winfo_screenheight()
        x = (self.sw - W) // 2
        try:
            bottom_margin = int(os.environ.get("FREEDOMPILOT_UI_BOTTOM", "44"))
        except Exception:
            bottom_margin = 44
        y = max(0, self.sh - H - bottom_margin)
        self.root.geometry(f"{W}x{H}+{x}+{y}")

        self.canvas = tk.Canvas(self.root, width=W, height=H, bg=MAGIC, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.update_idletasks()
        # Keep FreedomPilot' own overlay out of the screenshots the agent sees (unless testing).
        exclude_from_capture(self.root)

        # fonts
        self.f_header = tkfont.Font(family="Segoe UI", size=9, weight="bold")
        self.f_main = tkfont.Font(family="Segoe UI", size=12)
        self.f_thought = tkfont.Font(family="Segoe UI", size=9, slant="italic")
        self.f_footer = tkfont.Font(family="Segoe UI", size=9)
        self.f_btn = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        self.f_hint = tkfont.Font(family="Segoe UI", size=8)
        self.f_icon = tkfont.Font(family=ICON_FONT, size=13)
        self.f_icon_small = tkfont.Font(family=ICON_FONT, size=8)
        self.f_orb = tkfont.Font(family="Segoe UI", size=15, weight="bold")
        self.f_entry = tkfont.Font(family="Segoe UI", size=13)

        # transparent annotation overlay
        self.overlay = AnnotationOverlay(self.root, self.sw, self.sh)
        # отдельный курсор агента (не системный) — поверх аннотаций
        self.agent_cursor = AgentCursorOverlay(self.root, self.sw, self.sh)
        agent_cursor_state.set_hook(self._on_agent_cursor_event)
        self.root.lift()
        self._keep_on_top()

        # real-time screen observation + live preview window
        self.live = LiveScreen()
        self.live_preview = LivePreview(self.root, self.sw, self.sh)
        self.preview_pinned = False
        self._preview_updated = 0.0
        self._observe_info: dict[str, Any] = {}

        # UI pieces
        self._entry_placeholder_active = False
        self._drag_off: Optional[tuple[int, int]] = None
        self._load_logo()
        self._draw_bar()
        self._create_entry()
        self._draw_buttons()
        self._animate(force=True)
        self._update_buttons()
        self._bind_events()
        self._build_stop_pill()

        # hotkeys + TTS
        self._kb = None
        self._setup_hotkeys()
        self.tts = TTS()
        self.tts.start()

        # background probes and loops
        self.live.start()
        self._pending_welcome = True
        threading.Thread(target=self._probe_vision, name="freedompilot-vision-probe", daemon=True).start()
        self._tick_job = self.root.after(40, self._tick)
        self._greet_job = self.root.after(900, self._greet)

    # ======================================================================
    # Construction helpers
    # ======================================================================
    def _keep_on_top(self) -> None:
        try:
            self.root.attributes("-topmost", True)
            self.root.lift()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Фокус: панель не должна перехватывать ввод текста у приложений
    # ------------------------------------------------------------------
    def _track_foreground(self) -> None:
        """Запоминаем последнее окно чужого процесса, которое было в фокусе."""
        if os.name != "nt":
            return
        try:
            import ctypes

            u = ctypes.windll.user32
            hwnd = int(u.GetForegroundWindow() or 0)
            if not hwnd:
                return
            pid = ctypes.c_ulong(0)
            u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
            if int(pid.value) and int(pid.value) != os.getpid():
                self._last_foreign_hwnd = hwnd
        except Exception:
            pass

    def _restore_foreign_foreground(self) -> None:
        """Если в фокусе сейчас окно FreedomPilot — вернуть фокус последнему чужому окну.

        Клик по кнопке микрофона/орбу/полю делает активным окно панели, и тогда весь
        ввод (SendInput, Ctrl+V, type_text) уходит в панель, а не в Не блокнот/браузер.
        """
        if os.name != "nt":
            return
        try:
            import ctypes

            u = ctypes.windll.user32
            hwnd = int(u.GetForegroundWindow() or 0)
            if hwnd:
                pid = ctypes.c_ulong(0)
                u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
                if int(pid.value) and int(pid.value) != os.getpid():
                    return  # фокус уже у нужного (чужого) окна
            target = int(getattr(self, "_last_foreign_hwnd", 0) or 0)
            if not target or not u.IsWindow(ctypes.c_void_p(target)):
                return
            if u.IsIconic(ctypes.c_void_p(target)):
                u.ShowWindow(ctypes.c_void_p(target), 9)  # SW_RESTORE
            u.SetForegroundWindow(ctypes.c_void_p(target))
            print("[FreedomPilot] Фокус возвращён окну пользователя перед задачей.")
        except Exception:
            pass

    def _load_logo(self) -> None:
        """Логотип FreedomPilot: эмблема для орба и иконка окна (freedompilot/assets/logo*)."""
        try:
            from PIL import Image, ImageTk

            if os.path.exists(LOGO_ORB_PNG):
                img = Image.open(LOGO_ORB_PNG).convert("RGBA")
                self._logo_orb = ImageTk.PhotoImage(img, master=self.root)
            elif os.path.exists(LOGO_PNG):
                img = Image.open(LOGO_PNG).convert("RGBA").resize((42, 42), Image.LANCZOS)
                self._logo_orb = ImageTk.PhotoImage(img, master=self.root)
        except Exception as e:
            self._logo_orb = None
            print(f"[FreedomPilot] Логотип орба недоступен: {e}")
        try:
            if os.path.exists(LOGO_ICO):
                self.root.iconbitmap(LOGO_ICO)
            src = LOGO_APP_PNG if os.path.exists(LOGO_APP_PNG) else LOGO_PNG
            if os.path.exists(src):
                from PIL import Image, ImageTk

                icon = Image.open(src).convert("RGBA").resize((64, 64), Image.LANCZOS)
                self._logo_icon = ImageTk.PhotoImage(icon, master=self.root)
                self.root.iconphoto(True, self._logo_icon)
        except Exception as e:
            print(f"[FreedomPilot] Иконка окна недоступна: {e}")

    def _draw_bar(self) -> None:
        c = self.canvas
        # мягкий кант-тень, чтобы белая карточка читалась на любых обоях
        round_rect(c, BAR_X - 2, BAR_Y0 - 2, W - BAR_X + 2, BAR_Y1 + 2, 34, fill=BAR_SHADOW, outline="", tags=("bar",))
        round_rect(c, BAR_X, BAR_Y0, W - BAR_X, BAR_Y1, 32, fill=BAR_BG, outline=BAR_BORDER, width=1,
                   tags=("bar", "bar_drag"))
        c.create_line(BAR_X + 40, BAR_Y0 + 1, W - BAR_X - 40, BAR_Y0 + 1, fill="#1B2434", tags=("bar",))
        # input field
        round_rect(c, FIELD_X0, FIELD_Y0, FIELD_X1, FIELD_Y1, 20, fill=FIELD_BG, outline=FIELD_BORDER, width=1,
                   tags=("bar", "entry_field"))
        c.create_line(DIVIDER_X, CY - 14, DIVIDER_X, CY + 14, fill=BAR_BORDER, tags=("bar",))

    def _create_entry(self) -> None:
        c = self.canvas
        self.entry = tk.Entry(
            c, font=self.f_entry, bg=FIELD_BG, fg=TEXT, insertbackground=ACCENT,
            relief="flat", bd=0, highlightthickness=0, selectbackground=SELECT_BG,
            selectforeground=TEXT, justify="left",
        )
        c.create_window((FIELD_X0 + FIELD_X1) // 2, CY, window=self.entry,
                        width=FIELD_X1 - FIELD_X0 - 28, height=30, tags=("entry_win",))
        self._set_placeholder()

    def _draw_buttons(self) -> None:
        c = self.canvas
        # send
        sx, sy = BTN_SEND
        c.create_oval(sx - 19, sy - 19, sx + 19, sy + 19, fill="#1E293B", outline="#2A3648", width=1,
                      tags=("bar", "btn_send", "btn_send_bg"))
        c.create_text(sx, sy, text=ICON_SEND, font=self.f_icon, fill=ACCENT,
                      tags=("bar", "btn_send", "btn_send_ic"))
        # mic
        mx, my = BTN_MIC
        c.create_oval(mx - 21, my - 21, mx + 21, my + 21, fill="#1E293B", outline="#2A3648", width=1,
                      tags=("bar", "btn_mic", "btn_mic_bg"))
        c.create_text(mx, my, text=ICON_MIC, font=self.f_icon, fill=ACCENT,
                      tags=("bar", "btn_mic", "btn_mic_ic"))
        # stop
        tx, ty = BTN_STOP
        c.create_oval(tx - 21, ty - 21, tx + 21, ty + 21, fill="#0F172A", outline="#1B2434", width=1,
                      tags=("bar", "btn_stop", "btn_stop_bg"))
        c.create_text(tx, ty, text=ICON_STOP, font=self.f_icon, fill=DIM,
                      tags=("bar", "btn_stop", "btn_stop_ic"))
        # settings
        gx, gy = BTN_SETTINGS
        c.create_oval(gx - 19, gy - 19, gx + 19, gy + 19, fill="#1E293B", outline="#2A3648", width=1,
                      tags=("bar", "btn_settings", "btn_settings_bg"))
        c.create_text(gx, gy, text=ICON_SETTINGS, font=self.f_icon, fill=ACCENT,
                      tags=("bar", "btn_settings", "btn_settings_ic"))
        # close
        cx, cy = BTN_CLOSE
        c.create_oval(cx - 11, cy - 11, cx + 11, cy + 11, fill="#0F172A", outline=BAR_BORDER, width=1,
                      tags=("bar", "btn_close", "btn_close_bg"))
        c.create_text(cx, cy, text=ICON_CLOSE, font=self.f_icon_small, fill=MUTED,
                      tags=("bar", "btn_close", "btn_close_ic"))

    def _bind_events(self) -> None:
        c = self.canvas
        c.tag_bind("btn_send", "<Button-1>", lambda _e: self._on_send())
        c.tag_bind("btn_mic", "<Button-1>", lambda _e: self._toggle_mic())
        c.tag_bind("btn_stop", "<Button-1>", lambda _e: self._stop_all())
        c.tag_bind("btn_settings", "<Button-1>", lambda _e: self._open_settings())
        c.tag_bind("btn_close", "<Button-1>", lambda _e: self.close())
        c.tag_bind("orb_dyn", "<Button-1>", lambda _e: self._toggle_mic())
        c.tag_bind("confirm_yes", "<Button-1>", lambda _e: self._resolve_confirm(True))
        c.tag_bind("confirm_no", "<Button-1>", lambda _e: self._resolve_confirm(False))
        c.tag_bind("bubble_surface", "<Button-1>", lambda _e: self._focus_entry(False))
        c.tag_bind("entry_field", "<Button-1>", lambda _e: self._focus_entry(True))
        c.tag_bind("bar_drag", "<ButtonPress-1>", self._on_bar_press)
        c.tag_bind("bar_drag", "<B1-Motion>", self._on_bar_drag)

        self.entry.bind("<FocusIn>", self._on_entry_focus_in)
        self.entry.bind("<FocusOut>", self._on_entry_focus_out)
        self.entry.bind("<Return>", self._on_entry_return)
        self.entry.bind("<Escape>", self._on_escape_ui)
        self.entry.bind("<KeyRelease>", self._on_entry_change)
        self.root.bind("<Escape>", self._on_escape_ui)
        self.root.bind("<Return>", self._on_root_return)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_stop_pill(self) -> None:
        """Маленькая кликабельная кнопка «СТОП» на время задачи.

        Во время работы агента основная панель становится сквозной для мыши (чтобы клики агента
        проходили к окнам под ней), поэтому кнопка «Стоп» на панели нажатию недоступна. Этот
        отдельный маленький виджет сверху экрана остаётся кликабельным и останавливает задачу.
        """
        self._stop_win = tk.Toplevel(self.root)
        self._stop_win.overrideredirect(True)
        try:
            self._stop_win.attributes("-topmost", True)
            self._stop_win.configure(bg=RED_DARK)
        except Exception:
            pass
        pw, ph = 124, 30
        px = (self.sw - pw) // 2
        self._stop_win.geometry(f"{pw}x{ph}+{px}+8")
        lbl = tk.Label(
            self._stop_win, text="■  СТОП", bg=RED_DARK, fg="#FFFFFF",
            font=self.f_btn, cursor="hand2",
        )
        lbl.pack(fill="both", expand=True)
        lbl.bind("<Button-1>", lambda _e: self._stop_all())
        try:
            exclude_from_capture(self._stop_win)
        except Exception:
            pass
        self._stop_win.withdraw()
        self._stop_pill_shown = False

    def _sync_stop_pill(self) -> None:
        try:
            want = self.current_task is not None or self.confirm_task is not None
            if want and not self._stop_pill_shown:
                self._stop_win.deiconify()
                self._stop_win.lift()
                self._stop_win.attributes("-topmost", True)
                self._stop_pill_shown = True
            elif not want and self._stop_pill_shown:
                self._stop_win.withdraw()
                self._stop_pill_shown = False
        except Exception:
            pass

    def _setup_hotkeys(self) -> None:
        try:
            import keyboard  # type: ignore

            self._kb = keyboard
            keyboard.add_hotkey("ctrl+space", lambda: self._put("hotkey", {"name": "mic"}), suppress=False)
            keyboard.add_hotkey("ctrl+alt+f9", lambda: self._put("hotkey", {"name": "stop"}), suppress=False)
            keyboard.add_hotkey("ctrl+alt+y", lambda: self._put("hotkey", {"name": "confirm_yes"}), suppress=False)
            keyboard.add_hotkey("ctrl+alt+n", lambda: self._put("hotkey", {"name": "confirm_no"}), suppress=False)
            keyboard.add_hotkey("ctrl+alt+l", lambda: self._put("hotkey", {"name": "live_preview"}), suppress=False)
            keyboard.on_press_key("esc", self._esc_hook, suppress=False)
            print("[FreedomPilot] Горячие клавиши: Ctrl+Space — микрофон, Ctrl+Alt+F9 / Esc×2 — стоп, "
                  "Ctrl+Alt+Y/N — подтвердить/отменить, Ctrl+Alt+L — живой экран. "
                  "Во время задачи сверху экрана видна кликабельная кнопка «СТОП».")
        except Exception as e:
            self._kb = None
            print(f"[FreedomPilot] Глобальные горячие клавиши недоступны: {e}")

    def _esc_hook(self, _event: Any = None) -> None:
        self._put("esc", {"time": time.time()})

    def _put(self, kind: str, data: Optional[dict[str, Any]] = None, epoch: Optional[int] = None) -> None:
        self.events.put((epoch, kind, data or {}))

    # ======================================================================
    # Placeholder / focus
    # ======================================================================
    def _set_placeholder(self) -> None:
        try:
            self.entry.configure(state="normal")
        except Exception:
            pass
        self.entry.delete(0, tk.END)
        self.entry.configure(fg=MUTED)
        self.entry.insert(0, PLACEHOLDER_VOICE if self.voice_only else PLACEHOLDER)
        self._entry_placeholder_active = True
        if self.voice_only:
            try:
                self.entry.configure(state="readonly", readonlybackground=FIELD_BG, fg=MUTED)
            except Exception:
                pass
        self._update_buttons()

    def _clear_entry(self) -> None:
        if self.voice_only:
            self._set_placeholder()
            return
        try:
            self.entry.configure(state="normal")
        except Exception:
            pass
        self.entry.delete(0, tk.END)
        self.entry.configure(fg=TEXT)
        self._entry_placeholder_active = False
        self._update_buttons()

    def _refresh_placeholder(self) -> None:
        if self.voice_only:
            self._set_placeholder()
            return
        try:
            focused = self.root.focus_get() is self.entry
        except Exception:
            focused = False
        if self._entry_placeholder_active or (not focused and not self.entry.get().strip()):
            self._set_placeholder()
        elif not self._entry_placeholder_active:
            self._update_buttons()

    def _entry_text(self) -> str:
        if self.voice_only or self._entry_placeholder_active:
            return ""
        return self.entry.get().strip()

    def _focus_entry(self, _select: bool = True) -> None:
        if self.voice_only:
            # В режиме «только голосовой ввод» клик по полю включает микрофон.
            if not self.listening:
                self._start_listening()
            self._restore_foreign_foreground()
            return
        try:
            self.root.focus_force()
            self.entry.focus_set()
        except Exception:
            pass

    def _on_entry_focus_in(self, _event: Any = None) -> None:
        if self.voice_only:
            return
        if self._entry_placeholder_active:
            self.entry.delete(0, tk.END)
            self.entry.configure(fg=TEXT)
            self._entry_placeholder_active = False
        self._update_buttons()

    def _on_entry_focus_out(self, _event: Any = None) -> None:
        self.root.after(60, self._refresh_placeholder)

    def _on_entry_change(self, _event: Any = None) -> None:
        self._update_buttons()

    def _on_bar_press(self, event: Any) -> None:
        try:
            self._drag_off = (int(event.x_root) - self.root.winfo_x(), int(event.y_root) - self.root.winfo_y())
        except Exception:
            self._drag_off = None

    def _on_bar_drag(self, event: Any) -> None:
        if not self._drag_off:
            return
        try:
            nx = int(event.x_root) - self._drag_off[0]
            ny = int(event.y_root) - self._drag_off[1]
            self.root.geometry(f"+{nx}+{ny}")
        except Exception:
            pass

    # ======================================================================
    # Orb animation + buttons
    # ======================================================================
    def _animate(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_anim) < 0.05:
            return
        dt = 0.05 if self._last_anim == 0 else min(0.25, max(0.0, now - self._last_anim))
        self._last_anim = now
        self.phase += dt
        self.level_smooth += (self.level - self.level_smooth) * min(0.6, 0.1 + dt * 16.0)
        c = self.canvas
        try:
            c.delete("orb_dyn")
        except tk.TclError:
            return

        state = self.state
        cx, cy = ORB_CX, ORB_CY
        fg = STATE_COLORS.get(state, ACCENT)
        ph = self.phase
        tags = ("orb_dyn",)

        # base disc
        c.create_oval(cx - 23, cy - 23, cx + 23, cy + 23, fill="#0F172A", outline="#1F2A3A", width=1.5, tags=tags)

        def emblem(ring: str, inner_bg: str = "#0F172A", inner_outline: str = "") -> None:
            """Внутренний диск орба + логотип FreedomPilot (треугольная эмблема)."""
            c.create_oval(cx - 18, cy - 18, cx + 18, cy + 18, fill=inner_bg,
                          outline=inner_outline or ring, width=1.2, tags=tags)
            if self._logo_orb is not None:
                c.create_image(cx, cy, image=self._logo_orb, tags=tags)
            else:
                c.create_text(cx, cy, text="J", font=self.f_orb, fill=ring, tags=tags)

        if state == "idle":
            emblem(ACCENT, ACCENT_DEEP, "#1D4ED8")
            led = GREEN
        elif state == "listening":
            lvl = max(0.0, min(1.0, self.level_smooth))
            r1 = 24.5 + lvl * 6.0 + 1.2 * math.sin(ph * 10.0)
            c.create_oval(cx - r1 - 4.5, cy - r1 - 4.5, cx + r1 + 4.5, cy + r1 + 4.5,
                          outline=blend_hex(ORANGE, "#3A2A10", 0.55), width=1.4, tags=tags)
            c.create_oval(cx - r1, cy - r1, cx + r1, cy + r1, outline=ORANGE, width=2.4, tags=tags)
            emblem(ORANGE, ORANGE_DEEP, "#B9781E")
            led = ORANGE
        elif state == "thinking":
            emblem(VIOLET, VIOLET_DEEP, "#1D6FD8")
            start = (ph * 280.0) % 360.0
            c.create_arc(cx - 20, cy - 20, cx + 20, cy + 20, start=start, extent=110, style=tk.ARC,
                         outline=VIOLET, width=3, tags=tags)
            c.create_arc(cx - 20, cy - 20, cx + 20, cy + 20, start=(start + 180) % 360, extent=42,
                         style=tk.ARC, outline=blend_hex(VIOLET, "#0F2A44", 0.5), width=2, tags=tags)
            led = VIOLET
        elif state == "acting":
            emblem(GREEN, GREEN_DEEP, "#1D4ED8")
            start = (ph * 190.0) % 360.0
            c.create_arc(cx - 20.5, cy - 20.5, cx + 20.5, cy + 20.5, start=start, extent=78, style=tk.ARC,
                         outline=GREEN, width=2.6, tags=tags)
            c.create_arc(cx - 20.5, cy - 20.5, cx + 20.5, cy + 20.5, start=(start + 180) % 360, extent=78,
                         style=tk.ARC, outline=GREEN, width=2.6, tags=tags)
            led = GREEN
        elif state == "speaking":
            emblem(ACCENT, ACCENT_DEEP, "#1D4ED8")
            r1 = 24.5 + 1.8 * math.sin(ph * 9.0)
            c.create_oval(cx - r1, cy - r1, cx + r1, cy + r1, outline=ACCENT, width=2.2, tags=tags)
            c.create_arc(cx - 20, cy - 20, cx + 20, cy + 20, start=(ph * 160.0) % 360, extent=65,
                         style=tk.ARC, outline="#93C5FD", width=2, tags=tags)
            led = ACCENT
        elif state == "confirm":
            r1 = 25.0 + 1.6 * math.sin(ph * 6.0)
            c.create_oval(cx - r1, cy - r1, cx + r1, cy + r1, outline=ORANGE, width=2.4, tags=tags)
            emblem(ORANGE, ORANGE_DEEP, ORANGE)
            led = ORANGE
        elif state == "error":
            c.create_oval(cx - 25, cy - 25, cx + 25, cy + 25, outline=RED, width=2, tags=tags)
            emblem(RED, RED_DEEP, RED)
            led = RED
        else:
            emblem(fg, "#0F172A", fg)
            led = fg

        # small status LED at the top-right of the orb
        lx, ly = cx + 16, cy - 16
        c.create_oval(lx - 4, ly - 4, lx + 4, ly + 4, fill="#0F172A", outline="#0F172A", tags=tags)
        c.create_oval(lx - 2.6, ly - 2.6, lx + 2.6, ly + 2.6, fill=led, outline="", tags=tags)

        try:
            c.tag_bind("orb_dyn", "<Button-1>", lambda _e: self._toggle_mic())
        except Exception:
            pass

    def _update_buttons(self) -> None:
        c = self.canvas
        tts = getattr(self, "tts", None)
        tts_active = False
        if tts is not None:
            try:
                tts_active = bool(tts.is_speaking())
            except Exception:
                tts_active = False
        busy = (self.current_task is not None) or (self.confirm_task is not None)
        listening = bool(self.listening)
        stop_on = busy or listening or tts_active or self.state in {"speaking", "acting", "thinking"}
        has_text = False
        try:
            has_text = (not self.voice_only) and bool(self._entry_text())
        except Exception:
            has_text = False

        try:
            # send
            c.itemconfigure("btn_send_bg", fill=ACCENT if has_text else "#1E293B",
                            outline=ACCENT if has_text else "#2A3648")
            c.itemconfigure("btn_send_ic", fill="#0B1324" if has_text else DIM)
            # settings: в режиме «только голосовой ввод» подсвечена оранжевым
            if self.voice_only:
                c.itemconfigure("btn_settings_bg", fill=ORANGE_DEEP, outline=ORANGE)
                c.itemconfigure("btn_settings_ic", fill=ORANGE)
            else:
                c.itemconfigure("btn_settings_bg", fill="#1E293B", outline="#2A3648")
                c.itemconfigure("btn_settings_ic", fill=ACCENT)
            # mic
            if listening:
                c.itemconfigure("btn_mic_bg", fill=ORANGE_DEEP, outline=ORANGE)
                c.itemconfigure("btn_mic_ic", fill=ORANGE)
            elif busy:
                c.itemconfigure("btn_mic_bg", fill="#0F172A", outline="#1B2434")
                c.itemconfigure("btn_mic_ic", fill=DIM)
            else:
                c.itemconfigure("btn_mic_bg", fill="#1E293B", outline="#2A3648")
                c.itemconfigure("btn_mic_ic", fill=ACCENT)
            # stop
            if stop_on:
                c.itemconfigure("btn_stop_bg", fill=RED_DEEP, outline=RED)
                c.itemconfigure("btn_stop_ic", fill=RED)
            else:
                c.itemconfigure("btn_stop_bg", fill="#0F172A", outline="#1B2434")
                c.itemconfigure("btn_stop_ic", fill=DIM)
        except tk.TclError:
            pass

    def _set_state(self, state: str) -> None:
        if self.state != state:
            self.state = state
        self._update_buttons()
        self._animate(force=True)

    # ======================================================================
    # Entry actions
    # ======================================================================
    def _on_send(self) -> None:
        if self.confirm_task is not None:
            self._resolve_confirm(True)
            return
        if self.voice_only:
            self._show_bubble("ГОЛОСОВОЙ ВВОД",
                              "Включён только голосовой ввод: текст отключён. Нажмите Ctrl+Space или кнопку микрофона и говорите.",
                              kind="info")
            return
        text = self._entry_text()
        if not text:
            return
        if self.listening:
            self._cancel_listening(silent=True)
        self._clear_entry()
        self.submit_request(text)
        self._refresh_placeholder()

    def _on_entry_return(self, _event: Any = None) -> str:
        if self.confirm_task is not None:
            self._resolve_confirm(True)
            return "break"
        self._on_send()
        return "break"

    def _on_root_return(self, _event: Any = None) -> str:
        if self.confirm_task is not None:
            self._resolve_confirm(True)
            return "break"
        if self.voice_only:
            return "break"
        self._focus_entry()
        return "break"

    def _on_escape_ui(self, _event: Any = None) -> str:
        if self.confirm_task is not None:
            self._resolve_confirm(False)
            return "break"
        self._stop_all()
        return "break"

    # ======================================================================
    # Caption bubble
    # ======================================================================
    def _measure(self, text: str, font: tkfont.Font, width: int) -> int:
        try:
            item = self.canvas.create_text(0, 0, text=text, font=font, width=width, anchor="nw",
                                           tags=("bubble", "bubble_tmp"))
            bbox = self.canvas.bbox(item)
            self.canvas.delete(item)
            return max(0, int(bbox[3] - bbox[1])) if bbox else 0
        except tk.TclError:
            return 0

    def _truncate_to_fit(self, text: str, font: tkfont.Font, width: int, max_h: int) -> tuple[str, int]:
        text = text or ""
        if not text:
            return "", 0
        h = self._measure(text, font, width)
        if h <= max_h:
            return text, h
        lo, hi = 0, len(text)
        best = "…"
        best_h = self._measure(best, font, width)
        best_mid = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = text[:mid].rstrip() + "…"
            ch = self._measure(cand, font, width)
            if ch <= max_h:
                if mid > best_mid:
                    best, best_h, best_mid = cand, ch, mid
                lo = mid + 1
            else:
                hi = mid - 1
        return best, best_h

    def _show_bubble(
        self,
        header: str,
        text: str,
        *,
        kind: str = "working",
        thought: str = "",
        footer: str = "",
        confirm: bool = False,
    ) -> None:
        self.bubble = {
            "header": header or "",
            "text": text or "",
            "kind": kind,
            "thought": thought or "",
            "footer": footer or "",
            "confirm": bool(confirm),
        }
        self._bubble_updated = time.time()
        self._render_bubble()
        self._keep_on_top()

    def _clear_bubble(self) -> None:
        self.bubble = None
        try:
            self.canvas.delete("bubble")
        except tk.TclError:
            pass
        self._keep_on_top()

    def _render_bubble(self) -> None:
        c = self.canvas
        try:
            c.delete("bubble")
        except tk.TclError:
            return
        b = self.bubble
        if not b:
            return
        kind = b["kind"]
        header_color = {
            "assistant": ACCENT, "user": MUTED, "working": ACCENT,
            "confirm": ORANGE, "error": RED, "info": ACCENT,
        }.get(kind, ACCENT)
        border = {
            "assistant": "#2B4C7E", "user": BUBBLE_BORDER, "working": BUBBLE_BORDER_HI,
            "confirm": BUBBLE_CONFIRM, "error": BUBBLE_ERROR, "info": BUBBLE_BORDER,
        }.get(kind, BUBBLE_BORDER)

        x0, x1, pad, wrap = BUBBLE_X0, BUBBLE_X1, BUBBLE_PAD, BUBBLE_WRAP
        header = b["header"].upper()
        thought = b["thought"].strip()
        if len(thought) > 190:
            thought = thought[:189].rstrip() + "…"
        footer = b["footer"].strip()
        if len(footer) > 150:
            footer = footer[:149].rstrip() + "…"
        has_confirm = bool(b.get("confirm"))
        btn_h = 34 if has_confirm else 0

        h_header = self._measure(header or " ", self.f_header, wrap) or 16
        h_thought = self._measure(thought, self.f_thought, wrap) if thought else 0
        h_footer = self._measure(footer, self.f_footer, wrap) if footer else 0
        extra = pad * 2 + h_header + 6
        if thought:
            extra += 4 + h_thought
        if footer:
            extra += 6 + h_footer
        if has_confirm:
            extra += 10 + btn_h
        max_main_h = max(22, (BUBBLE_BOTTOM - BUBBLE_TOP_MIN) - extra)
        main_text, h_main = self._truncate_to_fit(b["text"], self.f_main, wrap, max_main_h)

        total_h = extra + h_main
        y1 = BUBBLE_BOTTOM
        y0 = max(BUBBLE_TOP_MIN, y1 - total_h)
        y1 = y0 + total_h

        # shadow + body
        round_rect(c, x0 + 2, y0 + 3, x1 + 2, y1 + 3, 20, fill=SHADOW, outline="", tags=("bubble",))
        round_rect(c, x0, y0, x1, y1, 18, fill=BUBBLE_BG, outline=border, width=1.4,
                   tags=("bubble", "bubble_surface"))
        # header
        y = y0 + pad
        dot_y = y + max(7, h_header // 2)
        c.create_oval(x0 + pad + 1, dot_y - 4, x0 + pad + 9, dot_y + 4, fill=header_color, outline="",
                      tags=("bubble", "bubble_surface"))
        c.create_text(x0 + pad + 17, y + (h_header / 2.0), text=header, font=self.f_header, fill=header_color,
                      anchor="w", tags=("bubble", "bubble_surface"))
        y += h_header
        # thought
        if thought:
            y += 4
            c.create_text(x0 + pad, y, text=thought, font=self.f_thought, fill=MUTED, width=wrap,
                          anchor="nw", tags=("bubble", "bubble_surface"))
            y += h_thought
        # main text
        y += 6
        if main_text:
            c.create_text(x0 + pad, y, text=main_text, font=self.f_main, fill=TEXT, width=wrap,
                          anchor="nw", tags=("bubble", "bubble_surface"))
            y += h_main
        # footer
        if footer:
            y += 6
            fcol = MUTED
            if footer.startswith("✓"):
                fcol = GREEN
            elif footer.startswith("!") or footer.startswith("Ошибка"):
                fcol = RED
            c.create_text(x0 + pad, y, text=footer, font=self.f_footer, fill=fcol, width=wrap,
                          anchor="nw", tags=("bubble", "bubble_surface"))
            y += h_footer
        # confirm buttons
        if has_confirm:
            y += 10
            by0, by1 = y, y + btn_h
            ymid = (by0 + by1) / 2.0
            yes_x0, yes_x1 = x0 + pad, x0 + pad + 172
            round_rect(c, yes_x0, by0, yes_x1, by1, btn_h / 2.0, fill=ACCENT, outline=ACCENT, width=1.4,
                       tags=("bubble", "confirm_yes"))
            c.create_text((yes_x0 + yes_x1) / 2.0, ymid, text="✓  Разрешить", font=self.f_btn, fill="#0B1324",
                          tags=("bubble", "confirm_yes"))
            no_x0, no_x1 = yes_x1 + 10, yes_x1 + 10 + 126
            round_rect(c, no_x0, by0, no_x1, by1, btn_h / 2.0, fill=RED_DEEP, outline="#7A2E33", width=1.4,
                       tags=("bubble", "confirm_no"))
            c.create_text((no_x0 + no_x1) / 2.0, ymid, text="✕  Отмена", font=self.f_btn, fill="#FCA5A5",
                          tags=("bubble", "confirm_no"))
            hint_x = no_x1 + 16
            if hint_x < x1 - 150:
                c.create_text(hint_x, ymid, text="Ctrl+Alt+Y — разрешить\nCtrl+Alt+N или Esc — отмена",
                              font=self.f_hint, fill=MUTED, anchor="w", justify="left",
                              tags=("bubble", "bubble_surface"))
        # rebind click tags (items were recreated)
        self._bind_bubble_tags()

    def _bind_bubble_tags(self) -> None:
        c = self.canvas
        c.tag_bind("confirm_yes", "<Button-1>", lambda _e: self._resolve_confirm(True))
        c.tag_bind("confirm_no", "<Button-1>", lambda _e: self._resolve_confirm(False))
        c.tag_bind("bubble_surface", "<Button-1>", lambda _e: self._focus_entry(False))

    # ======================================================================
    # Annotations
    # ======================================================================
    def _annotate(self, data: dict[str, Any]) -> None:
        try:
            self.overlay.annotate(data)
            self.root.lift()
        except Exception as e:
            print(f"[FreedomPilot] Ошибка аннотации: {e}")

    def _clear_annotations(self) -> None:
        try:
            self.overlay.clear()
        except Exception:
            pass

    # ======================================================================
    # Own cursor of the agent
    # ======================================================================
    def _on_agent_cursor_event(self, event: str, data: dict[str, Any]) -> None:
        """Вызывается из потока задачи — переправляем событие в UI-поток."""
        try:
            self._put("agent_cursor", {"event": event, **dict(data or {})})
        except Exception:
            pass

    def _handle_agent_cursor(self, data: dict[str, Any]) -> None:
        ev = str(data.get("event") or "")
        try:
            if ev == "move":
                self.agent_cursor.move_to(data.get("x"), data.get("y"))
            elif ev == "click":
                self.agent_cursor.click(data.get("x"), data.get("y"), str(data.get("button") or "left"))
            elif ev == "hide":
                self.agent_cursor.hide()
        except Exception as e:
            print(f"[FreedomPilot] Ошибка курсора агента: {e}")

    def _hide_agent_cursor(self) -> None:
        try:
            agent_cursor_state.hide()
        except Exception:
            pass
        try:
            self.agent_cursor.hide()
        except Exception:
            pass

    # ======================================================================
    # Request handling
    # ======================================================================
    @staticmethod
    def _short(text: Any, limit: int = 140) -> str:
        s = " ".join(str(text or "").split())
        if len(s) > limit:
            s = s[: max(1, limit - 1)].rstrip() + "…"
        return s

    # ======================================================================
    # Settings window
    # ======================================================================
    def _open_settings(self) -> None:
        try:
            if self._settings_win is not None and self._settings_win.winfo_exists():
                self._settings_win.deiconify()
                self._settings_win.lift()
                self._settings_win.attributes("-topmost", True)
                self._settings_win.focus_force()
                return
        except Exception:
            self._settings_win = None

        win = tk.Toplevel(self.root)
        self._settings_win = win
        win.title("Настройки — FreedomPilot")
        win.configure(bg=BAR_BG)
        win.resizable(False, False)
        try:
            win.attributes("-topmost", True)
        except Exception:
            pass
        try:
            if os.path.exists(LOGO_ICO):
                win.iconbitmap(LOGO_ICO)
        except Exception:
            pass
        w, h = 470, 300
        x = (self.sw - w) // 2
        y = max(0, (self.sh - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")

        header = tk.Frame(win, bg=BAR_BG)
        header.pack(fill="x", padx=18, pady=(16, 8))
        try:
            from PIL import Image, ImageTk

            ic = Image.open(LOGO_PNG).convert("RGBA").resize((44, 44), Image.LANCZOS)
            self._settings_logo = ImageTk.PhotoImage(ic, master=win)
            tk.Label(header, image=self._settings_logo, bg=BAR_BG).pack(side="left", padx=(0, 10))
        except Exception:
            pass
        tk.Label(header, text="Настройки FreedomPilot", bg=BAR_BG, fg=TEXT,
                 font=tkfont.Font(family="Segoe UI", size=13, weight="bold")).pack(side="left")

        body = tk.Frame(win, bg=BAR_BG)
        body.pack(fill="both", expand=True, padx=18, pady=(4, 8))
        f_opt = tkfont.Font(family="Segoe UI", size=11)
        f_hint = tkfont.Font(family="Segoe UI", size=9)

        v_voice = tk.BooleanVar(value=bool(self.voice_only))
        tk.Checkbutton(
            body, text="Только голосовой ввод  (текстовое поле отключено)", variable=v_voice,
            command=lambda: self._apply_voice_only_setting(bool(v_voice.get())),
            bg=BAR_BG, fg=TEXT, activebackground=BAR_BG, activeforeground=TEXT,
            selectcolor=ACCENT_DEEP, highlightthickness=0, bd=0, font=f_opt,
            anchor="w", cursor="hand2", padx=2, pady=4,
        ).pack(fill="x", anchor="w")
        tk.Label(body, text="Команды подаются голосом: Ctrl+Space или кнопка микрофона. "
                            "Клик по полю ввода тоже включает микрофон.",
                 bg=BAR_BG, fg=MUTED, font=f_hint, justify="left",
                 wraplength=w - 48).pack(fill="x", anchor="w", padx=24, pady=(0, 10))

        v_tts = tk.BooleanVar(value=bool(getattr(CONFIG, "tts_enabled", True)))
        tk.Checkbutton(
            body, text="Озвучивать ответы голосом (TTS)", variable=v_tts,
            command=lambda: self._apply_tts_setting(bool(v_tts.get())),
            bg=BAR_BG, fg=TEXT, activebackground=BAR_BG, activeforeground=TEXT,
            selectcolor=ACCENT_DEEP, highlightthickness=0, bd=0, font=f_opt,
            anchor="w", cursor="hand2", padx=2, pady=4,
        ).pack(fill="x", anchor="w")

        tk.Label(body, text="Настройки сохраняются в freedompilot_settings.json и применяются сразу.",
                 bg=BAR_BG, fg=DIM, font=f_hint, justify="left",
                 wraplength=w - 48).pack(fill="x", anchor="w", pady=(12, 0))

        footer = tk.Frame(win, bg=BAR_BG)
        footer.pack(fill="x", padx=18, pady=(0, 14))
        tk.Button(footer, text="Закрыть", command=self._close_settings,
                  bg=ACCENT, fg="#0B1324", activebackground=ACCENT_DARK, activeforeground="#0B1324",
                  relief="flat", bd=0, padx=16, pady=6, font=f_opt, cursor="hand2").pack(side="right")

        win.protocol("WM_DELETE_WINDOW", self._close_settings)
        try:
            exclude_from_capture(win)
        except Exception:
            pass
        win.lift()
        try:
            win.focus_force()
        except Exception:
            pass
        print("[FreedomPilot] Открыты настройки.")

    def _close_settings(self) -> None:
        try:
            if self._settings_win is not None and self._settings_win.winfo_exists():
                self._settings_win.destroy()
        except Exception:
            pass
        self._settings_win = None

    def _apply_voice_only_ui(self) -> None:
        # _set_placeholder сам выставляет state normal/readonly и нужный текст-подсказку.
        self._set_placeholder()

    def _apply_voice_only_setting(self, enabled: bool) -> None:
        enabled = bool(enabled)
        changed = enabled != bool(self.voice_only)
        self.voice_only = enabled
        try:
            CONFIG.voice_only = enabled
            save_settings({"voice_only": enabled})
        except Exception as e:
            print(f"[FreedomPilot] Не удалось сохранить voice_only: {e}")
        self._apply_voice_only_ui()
        print(f"[FreedomPilot] Только голосовой ввод: {'вкл' if enabled else 'выкл'}.")
        if enabled:
            self._show_bubble("ГОЛОСОВОЙ ВВОД",
                              "Включён только голосовой ввод: текст отключён. Нажмите Ctrl+Space и говорите.",
                              kind="info")
            if changed and not self.listening and self.current_task is None and self.confirm_task is None:
                self._start_listening()
        else:
            self._show_bubble("НАСТРОЙКИ", "Текстовый ввод включён.", kind="info")

    def _apply_tts_setting(self, enabled: bool) -> None:
        enabled = bool(enabled)
        try:
            CONFIG.tts_enabled = enabled
            save_settings({"tts_enabled": enabled})
        except Exception as e:
            print(f"[FreedomPilot] Не удалось сохранить tts_enabled: {e}")
        try:
            self.tts.enabled = enabled
        except Exception:
            pass
        if not enabled:
            # Фоновый поток TTS не убиваем: просто прерываем текущую фразу, а speak() молчит при enabled=False.
            try:
                self.tts.interrupt()
            except Exception:
                pass
        else:
            try:
                th = getattr(self.tts, "_thread", None)
                if th is None or not th.is_alive():
                    self.tts.start()
            except Exception:
                pass
        print(f"[FreedomPilot] Озвучивание ответов: {'вкл' if enabled else 'выкл'}.")
        self._show_bubble("НАСТРОЙКИ",
                          "Озвучивание ответов включено." if enabled else "Озвучивание ответов выключено.",
                          kind="info")

    def submit_request(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._cancel_state_reset()
        if text.startswith("/"):
            if self._handle_slash(text):
                return
        if self.current_task is not None:
            if len(self.pending) >= 3:
                self._show_bubble("ОЧЕРЕДЬ", "Слишком много задач в очереди. Нажмите Стоп, чтобы сбросить.", kind="info")
                return
            self.pending.append(text)
            self._show_bubble("В ОЧЕРЕДИ", f"#{len(self.pending)}: {self._short(text, 90)}", kind="info")
            return
        self._start_task(text)

    def _handle_slash(self, text: str) -> bool:
        low = text.lower().strip()
        if low in {"/help", "/?", "/помощь"}:
            self._show_bubble(
                "ПОМОЩЬ",
                "Напишите задачу или включите микрофон. Агент видит экран в реальном времени и управляет мышью/клавиатурой.\n"
                "Голос: Ctrl+Space. Стоп: красная кнопка «СТОП» сверху экрана (видна во время задачи), Esc×2 или Ctrl+Alt+F9; ещё скажите «стоп» голосом. В подтверждениях: Ctrl+Alt+Y — да, Ctrl+Alt+N — нет.\n"
                "Живой экран (превью): Ctrl+Alt+L или /live.\n"
                "Настройки: кнопка с шестерёнкой на панели или /settings (там же переключатель «Только голосовой ввод»).\n"
                "Обучение: /teach <правило> или «запомни: …»; /memory — что я знаю; /forget <№|текст> — забыть.\n"
                "Команды: /brain (облачный мозг), /vision [модель], /tts [голос], /live [on|off], /settings, /clear, /stop, /exit",
                kind="info",
            )
            return True
        if low in {"/settings", "/setting", "/настройки", "/настройка"}:
            self._open_settings()
            return True
        if low in {"/stop", "/стоп"}:
            self._stop_all()
            return True
        if low.startswith(("/teach", "/научи", "/запомни")):
            self._handle_teaching(text)
            return True
        if low == "/memory" or low.startswith("/memory ") or low in {"/память"} or low.startswith("/память "):
            sub = low.split(" ", 1)[1].strip() if " " in low else ""
            if sub in {"clear", "очистить", "сброс"}:
                clear_memory()
                self._show_bubble("ПАМЯТЬ", "Правила и факты очищены.", kind="info")
                return True
            self._show_memory_bubble()
            return True
        if low.startswith(("/forget", "/забудь")):
            arg = text.split(" ", 1)[1].strip() if " " in text else ""
            if not arg:
                self._show_bubble("ПАМЯТЬ", "Использование: /forget <номер правила|текст>", kind="info")
                return True
            ok, msg = delete_rule(arg)
            if ok:
                self._show_bubble("ЗАБЫТО", f"Удалил правило: «{self._short(msg, 140)}»", kind="info")
            else:
                n = remove_fact(arg)
                if n:
                    self._show_bubble("ЗАБЫТО", f"Удалил фактов: {n}", kind="info")
                else:
                    self._show_bubble("ПАМЯТЬ", msg, kind="info")
            return True
        if low in {"/clear", "/reset", "/сброс"}:
            self._clear_annotations()
            self.pending.clear()
            self.chat_history.clear()
            if self.current_task is None and not self.listening:
                self._clear_bubble()
            self._show_bubble("СБРОШЕНО", "Аннотации, очередь и история диалога очищены.", kind="info")
            return True
        if low in {"/live", "/экран"} or low.startswith("/live "):
            arg = text.strip()[5:].strip().lower() if low.startswith("/live ") else ""
            if arg in {"on", "вкл", "1", "true", "да"}:
                self.preview_pinned = True
            elif arg in {"off", "выкл", "0", "false", "нет"}:
                self.preview_pinned = False
            else:
                self.preview_pinned = not self.preview_pinned
            self._sync_live_preview(force=True)
            self._refresh_live_preview(time.time(), force=True)
            if self.preview_pinned:
                self._show_bubble("ЖИВОЙ ЭКРАН", "Окно реального времени закреплено: видно, что FreedomPilot видит прямо сейчас.",
                                  kind="info")
            else:
                self._show_bubble("ЖИВОЙ ЭКРАН", "Окно скрыто. Оно снова появится, пока FreedomPilot выполняет задачу.",
                                  kind="info")
            return True
        if low in {"/exit", "/quit", "/выход"}:
            self.root.after(0, self.close)
            return True
        if low == "/tts" or low.startswith("/tts "):
            rest = text.strip()[4:].strip()
            backend = (CONFIG.tts_backend or "silero").lower().strip()
            speaker = (CONFIG.silero_speaker or "aidar").strip() or "aidar"
            if not rest:
                voice = f"voice={speaker}" if backend == "silero" else f"voice={CONFIG.tts_voice_hint or 'по умолчанию'}"
                self._show_bubble("ГОЛОС", f"Озвучка: {backend} ({voice}).\n"
                                 "Сменить: /tts silero [aidar|baya|kseniya|xenia|eugene] | "
                                 "/tts onecore [Pavel|Irina] | /tts windows | /tts elevenlabs", kind="info")
                return True
            sub, _, arg = rest.partition(" ")
            sub_l = sub.lower().strip()
            arg = arg.strip()
            if sub_l in {"silero", "aidar", "baya", "kseniya", "xenia", "eugene"}:
                if sub_l != "silero":
                    speaker = sub_l
                elif arg:
                    speaker = arg.lower()
                if speaker not in {"aidar", "baya", "kseniya", "xenia", "eugene"}:
                    self._show_bubble("ГОЛОС", "Использование: /tts silero [aidar|baya|kseniya|xenia|eugene]", kind="info")
                    return True
                CONFIG.tts_backend = "silero"
                CONFIG.silero_speaker = speaker
                save_settings({"tts_backend": "silero", "silero_speaker": speaker})
                self._show_bubble("ГОЛОС", f"Голос Silero: {speaker} (тот же, что в промо-ролике).", kind="info")
                return True
            if sub_l == "onecore":
                CONFIG.tts_backend = "onecore"
                if arg:
                    CONFIG.tts_voice_hint = arg
                    save_settings({"tts_backend": "onecore", "tts_voice_hint": arg})
                else:
                    save_settings({"tts_backend": "onecore"})
                self._show_bubble("ГОЛОС", "Голос: OneCore" + (f" ({arg})" if arg else "") + ".", kind="info")
                return True
            if sub_l in {"windows", "local", "sapi"}:
                CONFIG.tts_backend = "windows"
                save_settings({"tts_backend": "windows"})
                self._show_bubble("ГОЛОС", "Голос: Windows SAPI.", kind="info")
                return True
            if sub_l in {"elevenlabs", "11labs", "eleven"}:
                CONFIG.tts_backend = "elevenlabs"
                save_settings({"tts_backend": "elevenlabs"})
                self._show_bubble("ГОЛОС", "Голос: ElevenLabs (нужен API key в конфиге).", kind="info")
                return True
            self._show_bubble("ГОЛОС",
                              "Использование: /tts silero [aidar|baya|kseniya|xenia|eugene] | "
                              "/tts onecore [Pavel|Irina] | /tts windows | /tts elevenlabs", kind="info")
            return True
        if low == "/brain" or low.startswith("/brain "):
            self._handle_brain_slash(text)
            return True
        if low == "/vision" or low.startswith("/vision "):
            rest = text.strip()[7:].strip()
            if not rest:
                info = self.vision_info or {}
                if info.get("ok"):
                    where = "облако" if info.get("provider") == "openai" else "локально"
                    msg = f"Модель зрения: {info['model']} ({where})\nМозг: {brain_status_line()}"
                elif info.get("need_key"):
                    msg = cloud_setup_hint()
                elif info:
                    msg = ("Vision-модель не найдена.\n"
                           "Локально: ollama pull qwen3-vl:8b\n"
                           "Облако: /brain provider openai|openrouter|gemini|gigachat|aistudio, затем /brain key <КЛЮЧ>.")
                else:
                    msg = "Определяю модель зрения…"
                self._show_bubble("ЗРЕНИЕ", msg, kind="info")
                return True

            sub, _, arg = rest.partition(" ")
            sub_l = sub.lower().strip()
            arg = arg.strip()
            if sub_l == "provider":
                prov = arg.lower()
                if prov not in {"ollama", "openai", "auto"}:
                    self._show_bubble("ЗРЕНИЕ", "Использование: /vision provider ollama|openai|auto", kind="info")
                    return True
                CONFIG.vision_provider = normalize_vision_provider(prov, default="openai")
                if CONFIG.vision_provider == "openai" and (not CONFIG.vision_model or is_local_ollama_name(CONFIG.vision_model)):
                    CONFIG.vision_model = ""
                elif CONFIG.vision_provider == "ollama" and (not CONFIG.vision_model or is_cloud_vision_name(CONFIG.vision_model)):
                    CONFIG.vision_model = "qwen3-vl:8b"
                save_settings({"vision_provider": CONFIG.vision_provider, "vision_model": CONFIG.vision_model})
                self.override_model = None
                self.override_provider = None
                self._start_vision_probe()
                self._show_bubble("ЗРЕНИЕ", f"Провайдер зрения: {CONFIG.vision_provider}. Проверяю модель…", kind="info")
                return True
            if sub_l == "key":
                if not arg:
                    self._show_bubble("ЗРЕНИЕ", "Использование: /vision key <API_KEY>", kind="info")
                    return True
                apply_cloud_config(api_key=arg, save=True)
                self.override_model = None
                self.override_provider = None
                self._start_vision_probe()
                self._show_bubble("КЛЮЧ СОХРАНЁН", "API-ключ сохранён (не показывается).\n" + brain_status_line(), kind="info")
                return True
            if sub_l == "url":
                if not arg.startswith(("http://", "https://")):
                    self._show_bubble("ЗРЕНИЕ", "Использование: /vision url https://api.openai.com/v1", kind="info")
                    return True
                CONFIG.openai_base_url = arg.rstrip("/")
                save_settings({"openai_base_url": CONFIG.openai_base_url})
                self._start_vision_probe()
                self._show_bubble("ЗРЕНИЕ", f"API URL: {CONFIG.openai_base_url}", kind="info")
                return True
            if sub_l == "openai-model":
                if not arg:
                    self._show_bubble("ЗРЕНИЕ", "Использование: /vision openai-model <имя_модели>", kind="info")
                    return True
                CONFIG.openai_model = arg
                save_settings({"openai_model": arg})
                self._start_vision_probe()
                self._show_bubble("ЗРЕНИЕ", f"Облачная модель: {arg}", kind="info")
                return True

            # /vision <model> — switch the active vision model (provider detected from the name)
            model_name = rest
            self.override_model = model_name
            self.override_provider = detect_provider_for_model(
                model_name,
                default=self.override_provider or CONFIG.vision_provider or "openai",
            )
            CONFIG.vision_model = model_name
            CONFIG.vision_provider = self.override_provider
            try:
                save_settings({"vision_model": model_name, "vision_provider": self.override_provider})
            except Exception as e:
                print(f"[FreedomPilot] Не удалось сохранить настройку: {e}")
            self._start_vision_probe()
            self._show_bubble("ЗРЕНИЕ", f"Проверяю модель зрения: {model_name} ({self.override_provider})…", kind="info")
            return True
        self._show_bubble("КОМАНДЫ",
                          "Неизвестная команда. Доступно: /help, /brain, /vision [модель], /live [on|off], /clear, /stop, /exit",
                          kind="info")
        return True

    # ------------------------------------------------------------------
    # Brain (cloud LLM) slash commands
    # ------------------------------------------------------------------
    @staticmethod
    def _brain_usage() -> str:
        return (
            "Команды: /brain provider openai|openrouter|gemini|groq|gigachat|aistudio|custom; "
            "/brain key <КЛЮЧ>; /brain model <имя>; /brain url <URL>; /brain local|cloud"
        )

    def _start_vision_probe(self) -> None:
        self.vision_info = {}
        threading.Thread(target=self._probe_vision, name="freedompilot-vision-probe", daemon=True).start()

    def _handle_brain_slash(self, text: str) -> None:
        rest = text.strip()[6:].strip()
        sub, _, arg = rest.partition(" ")
        sub = sub.lower().strip()
        arg = arg.strip()

        def _local_bubble() -> None:
            apply_local_brain(save=True)
            self.override_model = None
            self.override_provider = None
            self._start_vision_probe()
            self._show_bubble(
                "ЛОКАЛЬНЫЙ МОЗГ",
                f"Ollama · {active_brain_model()}\nЗрение: {CONFIG.vision_model}\n"
                "Если модели нет: ollama pull qwen3-vl:8b",
                kind="info",
            )

        def _cloud_bubble() -> None:
            apply_cloud_config(reset_vision=True, save=True)
            self.override_model = None
            self.override_provider = None
            self._start_vision_probe()
            key_note = "" if has_cloud_key() else "\nКлюч не задан — введите: /brain key <КЛЮЧ>"
            self._show_bubble(
                "ОБЛАЧНЫЙ МОЗГ",
                f"{cloud_preset()['title']} · {active_brain_model()}\n{CONFIG.openai_base_url}{key_note}",
                kind="info",
            )

        if not sub:
            if active_brain_provider() == "openai":
                key = "задан" if has_cloud_key() else "НЕ ЗАДАН"
                info = self.vision_info or {}
                vision = ""
                if info.get("ok"):
                    vision = f"\nЗрение: {info.get('model')} ({info.get('provider')})"
                msg = (
                    f"Мозг: облако · {cloud_preset()['title']} · {active_brain_model()}\n"
                    f"API: {CONFIG.openai_base_url}\nКлюч: {key}{vision}\n{self._brain_usage()}"
                )
            else:
                msg = f"Мозг: локально · Ollama · {active_brain_model()}\n{self._brain_usage()}"
            self._show_bubble("МОЗГ", msg, kind="info")
            return

        if sub in {"key", "api-key", "ключ"}:
            if not arg:
                self._show_bubble("МОЗГ", "Использование: /brain key <API_KEY>", kind="info")
                return
            apply_cloud_config(api_key=arg, save=True)
            self.override_model = None
            self.override_provider = None
            self._start_vision_probe()
            self._show_bubble("КЛЮЧ СОХРАНЁН", "API-ключ сохранён (не показывается).\n" + brain_status_line(), kind="info")
            return

        if sub in {"provider", "провайдер"}:
            name = arg.lower().strip()
            if name in {"local", "ollama", "локально"}:
                _local_bubble()
                return
            if name in {"cloud", "облако"}:
                _cloud_bubble()
                return
            if not name:
                self._show_bubble("МОЗГ", self._brain_usage(), kind="info")
                return
            normalized = normalize_cloud_provider(name)
            known = {
                "openai", "openrouter", "gemini", "google", "groq", "gigachat", "giga", "sber", "сбер",
                "aistudio", "ai-studio", "omni", "gigachat-omni", "giga-omni",
                "custom", "openai-compatible", "compatible",
                "ovhcloud", "ovh", "ovh-ai", "ovhcloud-ai", "ovh ai",
            }
            if name not in known:
                self._show_bubble("МОЗГ", "Провайдеры: openai, openrouter, gemini, groq, gigachat, aistudio, custom, ovhcloud.\n" + self._brain_usage(), kind="info")
                return
            apply_cloud_config(provider=normalized, reset_vision=True, save=True)
            self.override_model = None
            self.override_provider = None
            self._start_vision_probe()
            key_note = "" if has_cloud_key() else "\nКлюч не задан — введите: /brain key <КЛЮЧ>"
            self._show_bubble(
                "ОБЛАЧНЫЙ МОЗГ",
                f"{cloud_preset()['title']} · {active_brain_model()}\n{CONFIG.openai_base_url}{key_note}",
                kind="info",
            )
            return

        if sub in {"local", "ollama", "локально"}:
            _local_bubble()
            return

        if sub in {"cloud", "облако"}:
            _cloud_bubble()
            return

        if sub in {"model", "модель"}:
            if not arg:
                self._show_bubble("МОЗГ", f"Текущая модель: {active_brain_model()}", kind="info")
                return
            if active_brain_provider() == "openai":
                old = CONFIG.openai_model
                CONFIG.openai_model = arg
                if CONFIG.vision_model and CONFIG.vision_model == old:
                    CONFIG.vision_model = arg
                    save_settings({"openai_model": arg, "vision_model": arg})
                else:
                    save_settings({"openai_model": arg})
                self.override_model = None
                self.override_provider = None
                self._start_vision_probe()
                self._show_bubble("МОДЕЛЬ", f"Облачная модель: {arg}\nМозг: {brain_status_line()}", kind="info")
            else:
                CONFIG.model = arg
                save_settings({"model": arg})
                self._show_bubble("МОДЕЛЬ", f"Локальная модель Ollama: {arg}", kind="info")
            return

        if sub in {"url", "адрес"}:
            if not arg.startswith(("http://", "https://")):
                self._show_bubble("МОЗГ", "Использование: /brain url https://api.openai.com/v1", kind="info")
                return
            CONFIG.openai_base_url = arg.rstrip("/")
            save_settings({"openai_base_url": CONFIG.openai_base_url})
            self._start_vision_probe()
            self._show_bubble("МОЗГ", f"API URL: {CONFIG.openai_base_url}\nПровайдер: {cloud_preset()['title']}", kind="info")
            return

        if sub in {"setup", "wizard", "мастер"}:
            self._show_bubble(
                "МАСТЕР НАСТРОЙКИ",
                "Закройте оверлей и запустите в консоли:  run.bat --setup-brain\n"
                "Мастер предложит выбрать провайдера и вставить ключ (ввод скрыт).\n"
                "Или прямо здесь: /brain provider openai|openrouter|gemini|groq|gigachat|aistudio, затем /brain key <КЛЮЧ>.",
                kind="info",
            )
            return

        self._show_bubble("МОЗГ", "Неизвестная подкоманда.\n" + self._brain_usage(), kind="info")

    # ------------------------------------------------------------------
    # Обучение: /teach, «запомни: …», /memory, /forget
    # ------------------------------------------------------------------
    _TEACH_PREFIX_RE = re.compile(
        r"^\s*(?:запомни(?:\s*,?\s*что)?|выучи|научись)(?!\s*\?)\s*[:\-—,]?\s*(.+)$",
        re.IGNORECASE | re.DOTALL,
    )

    def _handle_teaching(self, text: str) -> bool:
        """Перехват явного обучения из чата оверлея. Возвращает True, если сообщение — обучение."""
        raw = (text or "").strip()
        low = raw.lower()
        for prefix in ("/teach", "/научи", "/запомни"):
            if low == prefix or low.startswith(prefix + " "):
                arg = raw[len(prefix):].strip(" :—-,")
                if not arg:
                    self._show_bubble(
                        "ОБУЧЕНИЕ",
                        "Использование: /teach <правило>.\n"
                        "Пример: /teach Если просят открыть программу, сначала ищи ярлык на рабочем столе.\n"
                        "/memory — что я знаю, /forget <№|текст> — удалить.",
                        kind="info",
                    )
                    return True
                self._apply_rule(arg)
                return True
        if low.startswith("/"):
            return False
        m = self._TEACH_PREFIX_RE.match(raw)
        if m:
            self._apply_rule(m.group(1).strip())
            return True
        return False

    def _apply_rule(self, text: str) -> None:
        res = add_rule(text, source="user")
        if not res.get("ok"):
            self._show_bubble("НЕ ЗАПИСАЛ", str(res.get("reason") or "Правило отклонено."), kind="error")
            return
        rule = res.get("rule") or {}
        rid = rule.get("id")
        rtext = str(rule.get("text") or text)
        if res.get("duplicate"):
            self._show_bubble(
                "УЖЕ ЗНАЮ",
                f"Такое правило уже есть, №{rid}:\n«{rtext}»\n/memory — все правила, /forget {rid} — удалить.",
                kind="info",
            )
            return
        note = f"\n/memory — все правила, /forget {rid} — удалить."
        if res.get("evicted"):
            note += f"\n(Заменил самое старое правило: «{self._short(res['evicted'], 60)}»)"
        self._show_bubble(f"ЗАПОМНИЛ ПРАВИЛО №{rid}", f"«{rtext}»" + note, kind="assistant")
        print(f"[Обучение] Правило №{rid}: {rtext}")

    def _show_memory_bubble(self) -> None:
        rules = get_rules(touch=False)
        facts = get_facts()
        lines: list[str] = []
        if rules:
            lines.append(f"Правила ({len(rules)}):")
            for r in rules:
                hits = int(r.get("hits") or 0)
                lines.append(f"{r.get('id')}. {self._short(str(r.get('text') or ''), 150)}  ×{hits}")
        else:
            lines.append("Правил пока нет. Научите: /teach <правило> или «запомни: …».")
        if facts:
            lines.append("")
            lines.append(f"Факты ({len(facts)}):")
            for f in facts[-12:]:
                lines.append("• " + self._short(str(f), 150))
        lines.append("")
        lines.append("/teach <правило> — научить, /forget <№|текст> — удалить, /memory clear — очистить всё.")
        self._show_bubble("ПАМЯТЬ И ОБУЧЕНИЕ", "\n".join(lines), kind="info")

    def _start_task(self, text: str) -> None:
        self._cancel_state_reset()
        # Если пользователь кликнул по панели (микрофон/орб/поле), фокус мог остаться у неё —
        # возвращаем его окну, в котором он работал, чтобы агент мог печатать в нём.
        self._restore_foreign_foreground()
        if self._handle_teaching(text):
            return
        prov = (self.override_provider or CONFIG.vision_provider or CONFIG.llm_provider or "openai").strip().lower()
        if self.override_model:
            prov = self.override_provider or detect_provider_for_model(
                self.override_model,
                default=CONFIG.vision_provider or "openai",
            )
        if prov not in {"ollama", "local", "auto"} and not has_cloud_key():
            self._set_state("error")
            self._show_bubble(
                "НУЖЕН API-КЛЮЧ",
                "Облачный мозг не настроен: не задан API-ключ.\n"
                "Запустите run.bat заново (мастер настройки) или введите здесь:\n"
                "/brain key <КЛЮЧ> — ключ сохранится в freedompilot_settings.json.",
                kind="error",
            )
            self._schedule_state_reset("idle", 4500)
            return
        self.task_seq += 1
        task = _Task(self.task_seq, text)
        self.current_task = task
        self.chat_history.append({"role": "user", "content": text})
        self.chat_history = self.chat_history[-12:]
        # Пока агент работает, собственные панели не должны перехватывать его клики
        # (они исключены из скриншотов, но физически лежат поверх экрана).
        self._set_own_windows_click_through(True)
        self._work = None
        self.confirm_task = None
        self.confirm_data = None
        self._clear_annotations()
        self._set_state("thinking")
        self._show_bubble("ВЫ", text, kind="user")
        print(f"\n[FreedomPilot] Задача: {text}")

        def _launch() -> None:
            if not self._alive or self.current_task is not task or task.cancel.is_set():
                return
            threading.Thread(target=self._run_task, args=(task,), name=f"freedompilot-task-{task.epoch}",
                             daemon=True).start()

        # let the user's request stay on screen for a moment
        self.root.after(240, _launch)

    def _run_task(self, task: _Task) -> None:
        def emit(kind: str, data: Optional[dict[str, Any]] = None) -> None:
            self.events.put((task.epoch, kind, dict(data or {})))

        def confirm(data: dict[str, Any]) -> bool:
            task.confirm_event.clear()
            task.confirm_result = False
            payload = dict(data or {})
            payload["task"] = task
            self.events.put((task.epoch, "confirm", payload))
            while not task.confirm_event.wait(0.1):
                if task.cancel.is_set():
                    return False
            return bool(task.confirm_result) and not task.cancel.is_set()

        try:
            agent = SkydiveAgent(
                emit=emit,
                confirm=confirm,
                should_stop=task.cancel.is_set,
                model=self.override_model,
                provider=self.override_provider,
                live=self.live,
            )
            # контекст прошлых реплик (без текущего запроса — он уже в goal)
            dialog = list(self.chat_history[:-1])[-8:] if self.chat_history else []
            answer = agent.run(task.goal, dialog=dialog)
            # _finish() уже отправил событие "final" — не дублируем (иначе ответ показывается и
            # печатается дважды).
            if not getattr(agent, "_final_emitted", False):
                emit("final", {"text": answer})
            if not task.cancel.is_set():
                emit("state", {"state": "speaking"})
                self.tts.speak(answer, wait=True)
                # Автообучение: только после штатно завершённой задачи без отмен пользователем.
                if getattr(agent, "completed", False) and not getattr(agent, "user_cancelled_step", False):
                    log = list(getattr(agent, "steps_log", []) or [])
                    threading.Thread(
                        target=self._learn_from_task,
                        args=(task.goal, answer, log),
                        name="freedompilot-learn", daemon=True,
                    ).start()
        except TaskCancelled:
            emit("cancelled", {})
        except LLMError as e:
            emit("error", {"text": str(e)})
        except Exception as e:
            emit("error", {"text": f"Непредвиденная ошибка: {e}"})
        finally:
            self.events.put((task.epoch, "task_done", {}))

    def _learn_from_task(self, goal: str, answer: str, steps_log: list[str]) -> None:
        """Фоновая авторефлексия: извлечь 0–2 устойчивых правила из завершённой задачи."""
        try:
            from .skydive_agent import learn_from_task

            lessons = learn_from_task(goal, answer, steps_log)
            if lessons:
                for t in lessons:
                    print(f"[Обучение] Усвоен урок: {t}")
                self.events.put((None, "learned", {"lessons": lessons}))
        except Exception as e:
            print(f"[Обучение] Авторефлексия пропущена: {e}")

    def _set_own_windows_click_through(self, enabled: bool) -> None:
        """Прозрачность для мыши у панели и окна живого экрана (клики проходят сквозь них)."""
        for wdg in (getattr(self, "root", None), getattr(getattr(self, "live_preview", None), "top", None)):
            if wdg is None:
                continue
            try:
                set_click_through(wdg, bool(enabled))
            except Exception:
                pass

    def _resolve_confirm(self, allowed: bool) -> None:
        task = self.confirm_task
        data = self.confirm_data or {}
        if task is None:
            return
        self.confirm_task = None
        self.confirm_data = None
        task.confirm_result = bool(allowed)
        task.confirm_event.set()
        if self.current_task is not task:
            return
        # Решение принято — выполнение продолжается, снова не мешаем кликам агента.
        self._set_own_windows_click_through(True)
        if allowed:
            action = str(data.get("action") or "Выполняю действие…")
            step = data.get("step", "?")
            self._work = {
                "header": f"ШАГ {step} ИЗ {CONFIG.max_vision_steps}",
                "thought": "Подтверждено пользователем — выполняю…",
                "action": action,
                "footer": "",
            }
            self._show_bubble(self._work["header"], action, kind="working", thought=self._work["thought"])
            self._set_state("acting")
        else:
            self._show_bubble("ОТМЕНЕНО", "Действие отклонено. Агент ищет другой способ…", kind="info")
            self._set_state("thinking")

    def _stop_all(self, reason: str = "Остановлено.") -> None:
        try:
            tts_active = bool(self.tts.is_speaking())
        except Exception:
            tts_active = False
        had_activity = bool(
            self.current_task is not None or self.confirm_task is not None or self.listening
            or tts_active or self.state in {"speaking", "thinking", "acting", "confirm", "error"}
        )
        if self.current_task is not None:
            t = self.current_task
            t.cancel.set()
            t.confirm_result = False
            t.confirm_event.set()
            self.current_task = None
        if self.confirm_task is not None:
            t = self.confirm_task
            t.cancel.set()
            t.confirm_result = False
            t.confirm_event.set()
            self.confirm_task = None
            self.confirm_data = None
        self.pending.clear()
        if self.listening:
            self.listening = False
            if self.listener_stop is not None:
                self.listener_stop.set()
            self.listener_stop = None
        self.voice_seq += 1
        try:
            self.tts.interrupt()
        except Exception:
            pass
        self._clear_annotations()
        self._hide_agent_cursor()
        self._cancel_state_reset()
        self._set_own_windows_click_through(False)
        self._work = None
        self.level = 0.0
        self._set_state("idle")
        if had_activity:
            print("[FreedomPilot] Остановлено пользователем.")
            self._show_bubble("ОСТАНОВЛЕНО", reason, kind="info")
        else:
            self._clear_bubble()

    # ======================================================================
    # Voice input
    # ======================================================================
    def _cancel_listening(self, silent: bool = False) -> None:
        if not self.listening:
            return
        self.listening = False
        self.voice_seq += 1
        if self.listener_stop is not None:
            self.listener_stop.set()
        self.listener_stop = None
        self.level = 0.0
        if self.current_task is None and self.confirm_task is None:
            self._set_state("idle")
        if not silent:
            self._show_bubble("МИКРОФОН", "Слушание остановлено.", kind="info")

    def _toggle_mic(self) -> None:
        if self.listening:
            self._cancel_listening()
            return
        # Микрофон доступен и во время задачи: чтобы можно было сказать «стоп».
        self._start_listening()
        # Клик по кнопке сделал окно панели активным — возвращаем фокус программе пользователя,
        # чтобы агент мог в неё печатать (а не в панель FreedomPilot).
        self._restore_foreign_foreground()

    def _start_listening(self) -> None:
        self._cancel_state_reset()
        try:
            self.tts.interrupt()
        except Exception:
            pass
        self.voice_seq += 1
        vid = self.voice_seq
        stop_ev = threading.Event()
        self.listener_stop = stop_ev
        self.listening = True
        self.level = 0.0
        self.level_smooth = 0.0
        self._set_state("listening")
        self._show_bubble("СЛУШАЮ", "Говорите…", kind="user", thought="Микрофон включён")
        threading.Thread(target=self._voice_worker, args=(vid, stop_ev), name="freedompilot-voice", daemon=True).start()

    def _get_stt(self):
        with self._stt_lock:
            if self._stt is None:
                from .stt import STT

                self._stt = STT()
            return self._stt

    def _voice_worker(self, vid: int, stop_ev: threading.Event) -> None:
        def on_level(value: float) -> None:
            self.events.put((None, "level", {"vid": vid, "value": value}))

        def on_state(state: str) -> None:
            self.events.put((None, "voice_state", {"vid": vid, "state": state}))

        try:
            self.events.put((None, "voice_state", {"vid": vid, "state": "loading"}))
            stt = self._get_stt()
            text = stt.listen_once(
                max_seconds=20.0,
                silence_seconds=1.25,
                on_level=on_level,
                on_state=on_state,
                stop_event=stop_ev,
            )
            self.events.put((None, "voice_result", {"vid": vid, "text": text or "", "cancelled": stop_ev.is_set()}))
        except Exception as e:
            self.events.put((None, "voice_error", {"vid": vid, "text": str(e)}))

    def _on_voice_state(self, data: dict[str, Any]) -> None:
        if data.get("vid") != self.voice_seq or not self.listening:
            return
        st = data.get("state")
        if st == "loading":
            self._set_state("listening")
            self._show_bubble("СЛУШАЮ", "Загружаю распознавание речи…", kind="user")
        elif st == "listening":
            self._set_state("listening")
            self._show_bubble("СЛУШАЮ", "Говорите…", kind="user")
        elif st == "speech":
            self._show_bubble("СЛУШАЮ", "Говорите…", kind="user", thought="Слышу речь…")
        elif st == "transcribing":
            self._set_state("thinking")
            self._show_bubble("РАСПОЗНАЮ", "Перевожу голос в текст…", kind="working")

    def _on_voice_result(self, data: dict[str, Any]) -> None:
        if data.get("vid") != self.voice_seq or not self.listening:
            return
        self.listening = False
        self.listener_stop = None
        self.level = 0.0
        if self.current_task is None and self.confirm_task is None:
            self._set_state("idle")
        if data.get("cancelled"):
            return
        text = str(data.get("text") or "").strip()
        if not text:
            hint = ("Скажите ещё раз." if self.voice_only
                    else "Попробуйте ещё раз или напишите текстом.")
            self._show_bubble("НЕ РАССЛЫШАЛ", hint, kind="info")
            return
        print(f"[Голос] {text}")
        # strip optional wake word ("FreedomPilot, ...")
        import re

        stripped = re.sub(r"^(?:эй\s+|hey\s+|окей\s+)?(?:фридомпилот|freedompilot)[\s,:!\-]*", "", text, flags=re.I).strip()
        if not stripped:
            self._show_bubble("СЛУШАЮ", "Да, слушаю. Что сделать?", kind="info")
            return
        low = stripped.lower().strip(" .,!?")
        if low in {"стоп", "остановись", "отмена", "отменить", "stop", "cancel"}:
            if self.current_task is not None or self.confirm_task is not None:
                self._stop_all()
            else:
                self._show_bubble("ОСТАНОВЛЕНО", "Остановлено.", kind="info")
            return
        if low in {"настройки", "открой настройки", "открыть настройки"}:
            self._open_settings()
            return
        if low in {"включи только голосовой ввод", "только голосовой ввод", "включи голосовой ввод"}:
            self._apply_voice_only_setting(True)
            return
        if low in {"выключи только голосовой ввод", "выключи голосовой ввод", "включи текстовый ввод"}:
            self._apply_voice_only_setting(False)
            return
        # Обычная команда голосом: submit_request поставит её в очередь, если задача уже идёт.
        self.submit_request(stripped)

    def _on_voice_error(self, data: dict[str, Any]) -> None:
        if data.get("vid") != self.voice_seq or not self.listening:
            return
        self.listening = False
        self.listener_stop = None
        self._set_state("error")
        self._show_bubble("МИКРОФОН", str(data.get("text") or "Ошибка распознавания речи."), kind="error")
        self._schedule_state_reset("idle", 3500)

    # ======================================================================
    # Startup / diagnostics
    # ======================================================================
    def _probe_vision(self) -> None:
        try:
            override_prov = self.override_provider
            if override_prov is None and self.override_model:
                override_prov = detect_provider_for_model(
                    self.override_model,
                    default=CONFIG.vision_provider or CONFIG.llm_provider,
                )
            res = resolve_vision_model(self.override_model, provider=override_prov or CONFIG.vision_provider)
            if res:
                self._put("vision_info", {"ok": True, "model": res[0], "provider": res[1]})
                return
            prov = (override_prov or CONFIG.vision_provider or CONFIG.llm_provider or "openai").strip().lower()
            is_local = prov in {"ollama", "local"}
            is_auto = prov == "auto"
            need_key = (not is_local) and (not is_auto) and not has_cloud_key()
            self._put("vision_info", {"ok": False, "need_key": need_key})
        except Exception as e:
            self._put("vision_info", {"ok": False, "error": str(e)})

    def _on_vision_info(self, data: dict[str, Any]) -> None:
        self.vision_info = data
        if data.get("ok"):
            where = "облако" if data.get("provider") == "openai" else "локально"
            print(f"[FreedomPilot] Мозг/зрение: {data.get('model')} ({where}, {data.get('provider')})")
            if self._pending_welcome:
                self._pending_welcome = False
                if self.current_task is None and not self.listening and self.bubble is None:
                    self._show_welcome()
        else:
            if data.get("need_key"):
                print("[FreedomPilot] " + cloud_setup_hint())
                header = "НУЖЕН API-КЛЮЧ"
                text = (
                    "Облачный мозг не настроен: не задан API-ключ.\n"
                    "Запустите run.bat заново — мастер предложит выбрать провайдера и вставить ключ.\n"
                    "Или введите здесь: /brain key <КЛЮЧ>  (сохранится в freedompilot_settings.json)."
                )
            else:
                print("[FreedomPilot] Vision-модель не найдена. Локально: ollama pull qwen3-vl:8b; "
                      "облако: /brain provider openai|openrouter|gemini|gigachat|aistudio, затем /brain key <КЛЮЧ>.")
                header = "НУЖНА VISION-МОДЕЛЬ"
                text = (
                    "Не найдена модель для зрения.\n"
                    "Локально (Ollama): ollama pull qwen3-vl:8b\n"
                    "Облако: /brain provider openai|openrouter|gemini|gigachat|aistudio, затем /brain key <КЛЮЧ>."
                )
            if self._pending_welcome:
                self._pending_welcome = False
                if self.current_task is None and not self.listening and self.bubble is None:
                    self._show_bubble(header, text, kind="error")

    def _show_welcome(self) -> None:
        info = self.vision_info or {}
        model_line = ""
        if info.get("ok"):
            where = "облако" if info.get("provider") == "openai" else "локально"
            model_line = f"Мозг: {info.get('model')} ({where}).\n"
        self._show_bubble(
            "FREEDOMPILOT НА СВЯЗИ",
            model_line +
            "Я вижу экран в реальном времени и управляю компьютером.\n"
            "Сначала думаю и отвечаю как в чате (показываю план), потом выполняю. Простые вопросы — просто отвечаю.\n"
            "Я учусь: «запомни: …» или /teach <правило> — запомню; /memory — что я знаю. "
            "После удачных задач сам сохраняю полезные уроки.\n"
            "Скажите или напишите задачу. Голос: Ctrl+Space. Стоп: кнопка «СТОП» сверху экрана, Esc×2 или Ctrl+Alt+F9.\n"
            "Окно живого экрана: Ctrl+Alt+L или /live.",
            kind="assistant",
        )

    def _greet(self) -> None:
        if not self._alive:
            return
        if self.tts.enabled and self.current_task is None and not self.listening:
            self.tts.speak("FreedomPilot на связи. Готов помочь.")

    # ======================================================================
    # State reset timers
    # ======================================================================
    def _schedule_state_reset(self, target: str, ms: int) -> None:
        self._cancel_state_reset()

        def _do() -> None:
            self._state_reset_job = None
            if not self._alive:
                return
            if self.current_task is None and self.state == "error" and not self.listening:
                self._set_state(target)

        try:
            self._state_reset_job = self.root.after(ms, _do)
        except Exception:
            self._state_reset_job = None

    def _cancel_state_reset(self) -> None:
        jid = self._state_reset_job
        self._state_reset_job = None
        if jid:
            try:
                self.root.after_cancel(jid)
            except Exception:
                pass

    # ======================================================================
    # Event processing
    # ======================================================================
    def _poll_events(self) -> None:
        for _ in range(160):
            try:
                epoch, kind, data = self.events.get_nowait()
            except queue.Empty:
                break
            if epoch is not None:
                task = self.current_task
                if task is None or task.epoch != epoch:
                    continue
            try:
                self._handle_event(kind, data, epoch)
            except Exception as e:
                print(f"[FreedomPilot] Ошибка обработки события {kind}: {e}")

    def _handle_event(self, kind: str, data: dict[str, Any], epoch: Optional[int]) -> None:
        if kind == "level":
            if self.listening and data.get("vid") == self.voice_seq:
                try:
                    self.level = max(0.0, min(1.0, float(data.get("value", 0.0))))
                except Exception:
                    pass
            return

        if kind == "hotkey":
            name = data.get("name")
            if name == "mic":
                self._toggle_mic()
            elif name == "stop":
                self._stop_all()
            elif name == "confirm_yes":
                self._resolve_confirm(True)
            elif name == "confirm_no":
                self._resolve_confirm(False)
            elif name == "live_preview":
                self._toggle_live_preview()
            return

        if kind == "esc":
            if self.confirm_task is not None:
                self._resolve_confirm(False)
                return
            now = float(data.get("time") or time.time())
            if now - self._last_esc <= 0.65:
                self._last_esc = 0.0
                self._stop_all()
            else:
                self._last_esc = now
            return

        if kind == "observe":
            self._observe_info = dict(data)
            return

        if kind == "agent_cursor":
            self._handle_agent_cursor(data)
            return

        if kind == "vision_info":
            self._on_vision_info(data)
            return
        if kind == "voice_state":
            self._on_voice_state(data)
            return
        if kind == "voice_result":
            self._on_voice_result(data)
            return
        if kind == "voice_error":
            self._on_voice_error(data)
            return

        if kind == "learned":
            # Автообучение после задачи (вне задачи: epoch=None).
            lessons = [str(x).strip() for x in (data.get("lessons") or []) if str(x).strip()]
            if not lessons:
                return
            try:
                speaking = bool(self.tts.is_speaking())
            except Exception:
                speaking = False
            if self.current_task is None and not self.listening and not speaking:
                text = "\n".join(f"• {self._short(t, 160)}" for t in lessons)
                self._show_bubble(
                    "ЗАПОМНИЛ (УЧУСЬ)",
                    text + "\n/memory — все правила, /forget <№> — удалить.",
                    kind="info",
                )
            return

        # ---- task-scoped events (epoch already validated) ----
        if kind == "state":
            st = data.get("state")
            if st == "thinking":
                self._set_state("thinking")
                goal = self.current_task.goal if self.current_task else ""
                if data.get("stale"):
                    self._show_bubble(
                        "СМОТРЮ ЗАНОВО",
                        f"Экран изменился, пока я думал (Δ {data.get('diff', '?')}) — беру самый свежий кадр…",
                        kind="working",
                        thought=f"Запрос: {self._short(goal, 130)}",
                    )
                elif self.bubble is None or self.bubble.get("kind") != "working" or not self._work:
                    self._show_bubble("ДУМАЮ…", "Смотрю экран в реальном времени и выбираю следующий шаг…",
                                      kind="working", thought=f"Запрос: {self._short(goal, 130)}")
            elif st == "acting":
                self._set_state("acting")
            elif st == "speaking":
                if self.tts.enabled:
                    self._set_state("speaking")
            return

        if kind == "plan":
            # Этап «размышление как в чате»: показываем рассуждение/ответ и план до начала действий.
            self._set_state("thinking")
            thinking = str(data.get("thinking") or "").strip()
            reply_text = str(data.get("reply") or "").strip()
            steps = [str(s).strip() for s in (data.get("plan") or []) if str(s).strip()]
            parts: list[str] = []
            if reply_text:
                parts.append(reply_text)
            elif thinking:
                parts.append(thinking)
            if steps:
                parts.append("\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)))
            body = "\n\n".join(parts) or thinking or reply_text
            needs_action = bool(data.get("needs_action"))
            thought = ""
            if needs_action and thinking and thinking != reply_text:
                thought = f"Рассуждение: {self._short(thinking, 160)}"
            self._work = None
            self._show_bubble(
                "ДУМАЮ КАК В ЧАТЕ · ПЛАН" if needs_action else "ОТВЕТ",
                body,
                kind="working" if needs_action else "assistant",
                thought=thought,
            )
            print(f"[FreedomPilot] План (как в чате): {self._short(body, 300)}")
            return

        if kind == "action":
            self._set_state("acting")
            self._work = {
                "header": str(data.get("header") or "ШАГ"),
                "thought": str(data.get("thought") or ""),
                "action": str(data.get("action") or ""),
                "footer": "",
            }
            self._show_bubble(self._work["header"], self._work["action"], kind="working",
                              thought=self._work["thought"])
            print(f"[FreedomPilot] {self._work['header']}: {self._work['action']}")
            return

        if kind == "action_result":
            ok = bool(data.get("ok", True))
            res = str(data.get("result") or "")
            if self._work:
                self._work["footer"] = ("✓ " if ok else "! ") + res[:200]
                self._show_bubble(self._work["header"], self._work["action"], kind="working",
                                  thought=self._work["thought"], footer=self._work["footer"])
            return

        if kind == "step_result":
            res = str(data.get("result") or "")
            self._work = None
            self._show_bubble("ДУМАЮ…", "Уточняю следующий шаг…", kind="working", thought=self._short(res, 160))
            return

        if kind == "annotation":
            self._annotate(data)
            return

        if kind == "annotation_clear":
            self._clear_annotations()
            return

        if kind == "confirm":
            task = data.get("task") or self.current_task
            self.confirm_task = task
            self.confirm_data = data
            # Нужно нажатие кнопок в пузыре — на время подтверждения панель снова ловит мышь.
            self._set_own_windows_click_through(False)
            self._set_state("confirm")
            action = str(data.get("action") or "")
            prompt = str(data.get("prompt") or "Подтвердить действие?")
            step = data.get("step", "?")
            thought = f"Шаг {step} · {action}" if action else ""
            self._show_bubble("ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ", prompt, kind="confirm", thought=thought, confirm=True)
            print(f"[FreedomPilot] Требуется подтверждение: {prompt}")
            return

        if kind == "final":
            text = str(data.get("text") or "Готово.")
            self._hide_agent_cursor()
            print(f"\n[{CONFIG.name}] {text}\n")
            self.chat_history.append({"role": "assistant", "content": text})
            self.chat_history = self.chat_history[-12:]
            self._work = None
            self._show_bubble(CONFIG.name.upper(), text, kind="assistant")
            if not self.tts.enabled:
                self._set_state("idle")
            return

        if kind == "cancelled":
            if self.current_task is not None:
                self._set_state("idle")
            return

        if kind == "error":
            msg = str(data.get("text") or "Неизвестная ошибка.")
            print(f"[FreedomPilot] Ошибка: {msg}")
            self._clear_annotations()
            self._set_state("error")
            self._show_bubble("ОШИБКА", msg, kind="error")
            self._schedule_state_reset("idle", 3000)
            return

        if kind == "task_done":
            task = self.current_task
            if task is not None and epoch == task.epoch:
                self.current_task = None
                self.confirm_task = None
                self.confirm_data = None
                self._work = None
                # Задача завершена — панель снова обычная (кнопки, поле ввода).
                self._set_own_windows_click_through(False)
                if self.state in {"thinking", "acting", "speaking", "confirm"}:
                    self._set_state("idle")
                if self.pending:
                    nxt = self.pending.pop(0)
                    self._start_task(nxt)
                else:
                    self._refresh_placeholder()
            return

    # ======================================================================
    # Live screen preview (real-time observation window)
    # ======================================================================
    def _live_preview_wanted(self) -> bool:
        return bool(
            self.preview_pinned
            or self.current_task is not None
            or self.confirm_task is not None
            or self.listening
        )

    def _sync_live_preview(self, force: bool = False) -> None:
        try:
            want = self._live_preview_wanted()
            if want and not self.live_preview.visible:
                self.live_preview.show()
                self._preview_updated = 0.0
            elif not want and self.live_preview.visible:
                self.live_preview.hide()
        except Exception as e:
            if force:
                print(f"[FreedomPilot] Живой экран: {e}")

    def _refresh_live_preview(self, now: float, force: bool = False) -> None:
        if not self.live_preview.visible:
            return
        if not force and (now - self._preview_updated) < 0.09:
            return
        self._preview_updated = now
        try:
            img, stats = self.live.latest_preview()
        except Exception:
            img, stats = None, {}
        observe = self._observe_info if self.current_task is not None else None
        try:
            self.live_preview.update_frame(img, stats, observe)
        except Exception as e:
            print(f"[FreedomPilot] Ошибка обновления живого экрана: {e}")

    def _toggle_live_preview(self) -> None:
        self.preview_pinned = not self.preview_pinned
        self._sync_live_preview(force=True)
        self._refresh_live_preview(time.time(), force=True)
        if self.preview_pinned:
            self._show_bubble(
                "ЖИВОЙ ЭКРАН",
                "Окно реального времени закреплено: видно, что FreedomPilot видит прямо сейчас.",
                kind="info",
            )
        else:
            self._show_bubble(
                "ЖИВОЙ ЭКРАН",
                "Окно скрыто. Оно появится снова, пока FreedomPilot выполняет задачу или слушает микрофон.",
                kind="info",
            )

    # ======================================================================
    # Main loop
    # ======================================================================
    def _tick(self) -> None:
        if not self._alive:
            return
        try:
            self._track_foreground()
            self._poll_events()
            self._sync_stop_pill()
            now = time.time()
            if not self.listening and self.level > 0.0:
                self.level = 0.0
            self._animate()
            self._sync_live_preview()
            self._refresh_live_preview(now)
            b = self.bubble
            if b and self.current_task is None and self.confirm_task is None and not self.listening:
                timeout = AUTO_HIDE.get(str(b.get("kind")))
                if timeout:
                    try:
                        tts_active = bool(self.tts.is_speaking())
                    except Exception:
                        tts_active = False
                    if not tts_active and (now - self._bubble_updated) > timeout:
                        self._clear_bubble()
        except Exception as e:
            print(f"[FreedomPilot] Ошибка UI-цикла: {e}")
        finally:
            if self._alive:
                try:
                    self._tick_job = self.root.after(40, self._tick)
                except Exception:
                    self._alive = False

    def close(self) -> None:
        if not self._alive:
            return
        self._alive = False
        for attr in ("_tick_job", "_greet_job", "_state_reset_job"):
            jid = getattr(self, attr, None)
            if jid:
                setattr(self, attr, None)
                try:
                    self.root.after_cancel(jid)
                except Exception:
                    pass
        for task in (self.current_task, self.confirm_task):
            if task is not None:
                task.cancel.set()
                task.confirm_result = False
                task.confirm_event.set()
        self.current_task = None
        self.confirm_task = None
        if self.listener_stop is not None:
            self.listener_stop.set()
        self.preview_pinned = False
        try:
            self.live_preview.destroy()
        except Exception:
            pass
        try:
            self.live.stop()
        except Exception:
            pass
        try:
            self.tts.stop()
        except Exception:
            pass
        try:
            if self._kb is not None:
                self._kb.unhook_all()
        except Exception:
            pass
        try:
            agent_cursor_state.set_hook(None)
            agent_cursor_state.hide()
        except Exception:
            pass
        try:
            self.agent_cursor.destroy()
        except Exception:
            pass
        try:
            self.overlay.destroy()
        except Exception:
            pass
        try:
            if getattr(self, "_stop_win", None) is not None:
                self._stop_win.destroy()
        except Exception:
            pass
        try:
            if self._settings_win is not None and self._settings_win.winfo_exists():
                self._settings_win.destroy()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass
        print("[FreedomPilot] Выход.")

    def run(self) -> int:
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.close()
        return 0


def run_skydive(*, model: Optional[str] = None, provider: Optional[str] = None) -> int:
    """Launch the FreedomPilot overlay UI (blocking)."""
    ui = SkydiveUI(model=model, provider=provider)
    return ui.run()



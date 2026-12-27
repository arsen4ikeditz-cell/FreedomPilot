from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import shutil
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus

from . import agent_cursor
from .config import CONFIG
from .memory import add_fact, clear_memory, get_facts


def hide_cursor() -> None:
    """Hide the system mouse cursor so the agent's movements don't bother the user."""
    ctypes.windll.user32.ShowCursor(False)


def show_cursor() -> None:
    """Show the system mouse cursor again after the agent is done."""
    ctypes.windll.user32.ShowCursor(True)


def _get_real_cursor_pos() -> tuple[int, int] | None:
    """Текущая позиция системного курсора пользователя (чтобы вернуть его на место)."""
    if os.name != "nt":
        return None
    try:
        class _POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = _POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    except Exception:
        pass
    return None


def _set_real_cursor_pos(x: int, y: int) -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
    except Exception:
        pass


def is_dangerous_command(cmd: str) -> bool:
    low = cmd.lower()
    return any(p.lower() in low for p in CONFIG.dangerous_patterns)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Ввод текста и клавиш через Win32 SendInput (не зависит от раскладки клавиатуры)
# ---------------------------------------------------------------------------
# pyautogui.write()/hotkey() на Windows берут коды клавиш из текущей раскладки: при русской
# раскладке латинские буквы получают код -1 и просто не нажимаются (работали только цифры),
# а Ctrl+V не срабатывал. Поэтому текст вводим как UTF-16 (KEYEVENTF_UNICODE), а клавиши и
# сочетания — по виртуальным кодам (VK), которые одинаковы в любой раскладке.

_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_UNICODE = 0x0004
_INPUT_KEYBOARD = 1

# клавиши, которым Windows требует флаг EXTENDEDKEY
_EXTENDED_VKS = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,  # pageup/pagedown/end/home/стрелки
    0x2C, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D, 0x90,        # printscreen/insert/delete/win/apps/numlock
}

_VK_NAMES: dict[str, int] = {
    "ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B,
    "enter": 0x0D, "esc": 0x1B, "tab": 0x09, "space": 0x20,
    "backspace": 0x08, "delete": 0x2E, "insert": 0x2D,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "capslock": 0x14, "numlock": 0x90, "scrolllock": 0x91,
    "printscreen": 0x2C, "pause": 0x13, "apps": 0x5D,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}

if os.name == "nt":
    from ctypes import wintypes

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("_pad", ctypes.c_byte * 32)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]
else:  # заглушка для не-Windows (ветки SendInput там не вызываются)
    _INPUT = None  # type: ignore[assignment]


def _kb_input(vk: int = 0, scan: int = 0, flags: int = 0) -> Any:
    inp = _INPUT()
    inp.type = _INPUT_KEYBOARD
    inp.u.ki.wVk = vk
    inp.u.ki.wScan = scan
    inp.u.ki.dwFlags = flags
    inp.u.ki.time = 0
    inp.u.ki.dwExtraInfo = 0
    return inp


def _vk_event(vk: int, up: bool = False) -> Any:
    flags = _KEYEVENTF_KEYUP if up else 0
    if vk in _EXTENDED_VKS:
        flags |= _KEYEVENTF_EXTENDEDKEY
    try:
        scan = int(ctypes.windll.user32.MapVirtualKeyW(vk, 0)) & 0xFF
    except Exception:
        scan = 0
    return _kb_input(vk=vk, scan=scan, flags=flags)


def _unicode_event(unit: int, up: bool = False) -> Any:
    flags = _KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if up else 0)
    return _kb_input(vk=0, scan=unit, flags=flags)


def _send_inputs_count(items: list[Any]) -> int:
    """SendInput с точным числом реально принятых событий (0 при ошибке)."""
    if os.name != "nt" or not items:
        return 0
    try:
        arr = (_INPUT * len(items))(*items)
        sent = int(ctypes.windll.user32.SendInput(len(items), arr, ctypes.sizeof(_INPUT)))
        return max(0, min(sent, len(items)))
    except Exception:
        return 0


def _send_inputs(items: list[Any]) -> bool:
    return _send_inputs_count(items) == len(items)


def _force_keyup(event: Any, retries: int = 6) -> bool:
    """Гарантированно отпустить клавишу, даже если SendInput вернул частичный результат."""
    for _ in range(max(1, retries)):
        if _send_inputs_count([event]) == 1:
            return True
        time.sleep(0.012)
    return False


def _press_vk(vk: int) -> bool:
    down = _vk_event(vk)
    up = _vk_event(vk, up=True)
    for _ in range(4):
        sent = _send_inputs_count([down, up])
        if sent == 2:
            time.sleep(0.015)
            return True
        if sent == 1:
            # Key-down дошёл, key-up потерялся — иначе клавиша «залипнет» и пойдёт автоповтор.
            _force_keyup(up)
            time.sleep(0.015)
            return True
        time.sleep(0.012)
    return False


def _press_combo(vks: list[int], hold: float = 0.05) -> bool:
    """Нажать сочетание клавиш по виртуальным кодам (например, Ctrl+V = [0x11, 0x56]).

    Каждую клавишу отправляем отдельно и обязательно отпускаем все уже нажатые,
    даже если очередной SendInput был принят частично.
    """
    if not vks:
        return False
    pressed: list[int] = []
    all_down = True
    for vk in vks:
        ok = False
        for _ in range(4):
            if _send_inputs_count([_vk_event(vk)]) == 1:
                pressed.append(vk)
                ok = True
                break
            time.sleep(0.012)
        if not ok:
            all_down = False
            break
    time.sleep(max(0.01, hold))
    all_up = True
    for vk in reversed(pressed):
        if not _force_keyup(_vk_event(vk, up=True)):
            all_up = False
    time.sleep(0.02)
    return all_down and all_up and len(pressed) == len(vks)


def _vk_for_key(key: str) -> int | None:
    """Имя клавиши → виртуальный код Windows (не зависит от раскладки)."""
    k = _normalize_key(key)
    if not k:
        return None
    if k in _VK_NAMES:
        return _VK_NAMES[k]
    if len(k) == 1:
        ch = k
        if ch.isascii() and ch.isalpha():
            return ord(ch.upper())
        if ch.isdigit():
            return ord(ch)
        if os.name == "nt":
            try:
                res = int(ctypes.windll.user32.VkKeyScanW(ord(ch)))
                if res != -1 and (res & 0xFF) != 0xFF:
                    return res & 0xFF
            except Exception:
                pass
    return None


def _send_unicode_unit(unit: int) -> bool:
    """Отправить один UTF-16 code unit парой key-down/key-up и проверить доставку.

    SendInput может принять только часть массива при переполненной очереди ввода.
    Поэтому пару отправляем атомарно; при sent == 1 обязательно дожимаем key-up,
    иначе клавиша «залипает» и Windows начинает повторять последний символ.
    """
    down = _unicode_event(unit, up=False)
    up = _unicode_event(unit, up=True)
    for _ in range(4):
        sent = _send_inputs_count([down, up])
        if sent == 2:
            return True
        if sent == 1:
            return _force_keyup(up)
        time.sleep(0.012)
    return False


def _send_unicode_text(text: str, delay: float = 0.02) -> bool:
    """Ввести любой текст (кириллица, латиница, символы, переносы строк) через KEYEVENTF_UNICODE.

    Работает в любой раскладке: символы передаются как UTF-16, а не как коды клавиш.
    Для длинных и многострочных текстов tool_type_text сначала использует вставку из буфера
    (Ctrl+V), а этот путь остаётся для коротких строк и как резервный. Здесь каждое событие
    проверяется: это исключает потерю key-up и «залипание» с автоповтором последнего символа.
    Пауза между символами 20 мс: замер на этом ПК показал, что Блокнот Windows 11
    (RichEditD2DPT) при паузе 2 мс теряет и дублирует символы («оооооо…», «……»),
    а при 20 мс строка «Привет! Это FreedomPilot — голосовой ИИ-ассистент для Windows.»
    вводится без искажений.
    Возвращает True, только если все символы приняты SendInput.
    """
    if os.name != "nt" or not text:
        return False
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    sent_any = False
    try:
        for ch in s:
            if ch == "\n":
                if not _press_vk(0x0D):  # Enter
                    return False
                sent_any = True
                time.sleep(0.015)
                continue
            if ch == "\t":
                if not _press_vk(0x09):  # Tab
                    return False
                sent_any = True
                time.sleep(0.015)
                continue
            raw = ch.encode("utf-16-le")
            for i in range(0, len(raw), 2):
                unit = raw[i] | (raw[i + 1] << 8)
                if not _send_unicode_unit(unit):
                    return False
                sent_any = True
                if delay > 0:
                    time.sleep(delay)
    except Exception:
        return False
    return sent_any


# ---------------------------------------------------------------------------
# Commands / files
# ---------------------------------------------------------------------------

def tool_run_command(command: str, cwd: str | None = None, timeout: int = 60) -> str:
    """Run a shell command (PowerShell on Windows) and return output."""
    if not command or not command.strip():
        return "Ошибка: пустая команда."
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        out = (completed.stdout or "") + (("\n" + completed.stderr) if completed.stderr else "")
        out = out.strip()
        if len(out) > 8000:
            out = out[:8000] + "\n... (вывод обрезан)"
        if not out:
            out = f"(команда выполнена, код выхода {completed.returncode}, вывода нет)"
        else:
            out = f"(код выхода {completed.returncode})\n{out}"
        return out
    except subprocess.TimeoutExpired:
        return f"Ошибка: команда превысила таймаут {timeout} сек."
    except Exception as e:
        return f"Ошибка выполнения команды: {e}"


def tool_read_file(path: str, max_chars: int = 12000) -> str:
    try:
        p = Path(path).expanduser()
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            return text[:max_chars] + f"\n... (файл обрезан, всего {len(text)} символов)"
        return text
    except Exception as e:
        return f"Ошибка чтения файла: {e}"


def tool_write_file(path: str, content: str) -> str:
    try:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"OK: записано в {p} ({len(content)} символов)"
    except Exception as e:
        return f"Ошибка записи файла: {e}"


def tool_list_dir(path: str = ".") -> str:
    try:
        p = Path(path).expanduser()
        if not p.exists():
            return f"Ошибка: путь не существует: {p}"
        if p.is_file():
            return f"{p} (файл, {p.stat().st_size} байт)"
        items = []
        for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            mark = "<DIR>" if child.is_dir() else f"{child.stat().st_size}B"
            items.append(f"{mark:>10}  {child.name}")
        if not items:
            return f"{p} (пустая папка)"
        if len(items) > 200:
            items = items[:200] + ["... (список обрезан)"]
        return str(p) + "\n" + "\n".join(items)
    except Exception as e:
        return f"Ошибка чтения папки: {e}"


# ---------------------------------------------------------------------------
# Browsers / apps
# ---------------------------------------------------------------------------

def tool_open_url(url: str) -> str:
    try:
        url = (url or "").strip()
        if not url:
            return "Ошибка: пустой URL."
        if "://" not in url and not url.startswith(("mailto:", "tel:")):
            url = "https://" + url
        webbrowser.open(url)
        return f"OK: открыл URL {url}"
    except Exception as e:
        return f"Ошибка открытия URL: {e}"


def tool_search_web(query: str) -> str:
    try:
        q = (query or "").strip()
        if not q:
            return "Ошибка: пустой поисковый запрос."
        url = "https://yandex.ru/search/?text=" + quote_plus(q)
        webbrowser.open(url)
        return f"OK: ищу в браузере: {q}"
    except Exception as e:
        return f"Ошибка поиска: {e}"


APP_ALIASES: dict[str, str] = {
    "калькулятор": "calc.exe", "calculator": "calc.exe", "calc": "calc.exe",
    "блокнот": "notepad.exe", "notepad": "notepad.exe",
    "проводник": "explorer.exe", "explorer": "explorer.exe", "файлы": "explorer.exe",
    "paint": "mspaint.exe", "пейнт": "mspaint.exe", "рисование": "mspaint.exe", "mspaint": "mspaint.exe",
    "браузер": "msedge.exe", "edge": "msedge.exe", "microsoft edge": "msedge.exe", "msedge": "msedge.exe",
    "chrome": "chrome.exe", "хром": "chrome.exe", "гугл хром": "chrome.exe", "google chrome": "chrome.exe",
    "opera": "opera.exe", "опера": "opera.exe", "opera gx": "launcher.exe",
    "word": "winword.exe", "ворд": "winword.exe", "excel": "excel.exe", "эксель": "excel.exe",
    "cmd": "cmd.exe", "командная строка": "cmd.exe", "terminal": "wt.exe", "терминал": "wt.exe",
    "settings": "ms-settings:", "настройки": "ms-settings:", "параметры": "ms-settings:",
    "roblox": "roblox player", "роблокс": "roblox",
    "steam": "steam.exe", "стим": "steam.exe",
    "discord": "discord.exe", "дискорд": "discord.exe",
    "telegram": "telegram.exe", "телеграм": "telegram.exe", "tg": "telegram.exe",
    "spotify": "spotify.exe", "спотифай": "spotify.exe",
}


def _resolve_truncated_path(target: str) -> Path | None:
    """Найти файл/ярлык, если модель написала обрезанное имя с многоточием.

    Пример: «C:\\Users\\User\\Desktop\\NoDrama...» → ищем в папке «Desktop» элементы,
    имя которых начинается с «NoDrama»; при нескольких совпадениях берём точное
    совпадение основы (NoDrama.lnk), иначе — самый короткий вариант.
    """
    t = (target or "").strip().strip('"')
    if "..." not in t and "…" not in t:
        return None
    norm = t.replace("…", "...")
    sep = "\\" if "\\" in norm else ("/" if "/" in norm else "")
    if sep:
        head, _, tail = norm.rpartition(sep)
    else:
        head, tail = "", norm
    idx = tail.find("...")
    if idx <= 0:
        return None
    prefix = tail[:idx].strip().lower()
    if not prefix:
        return None
    base = Path(head) if head else (Path.home() / "Desktop")
    # если и в папке есть многоточие — поднимаемся вверх до существующего каталога
    while str(base) not in {"", ".", "/"} and not base.exists() and ("..." in str(base) or "…" in str(base)):
        base = base.parent
    if not base.exists():
        base = Path.home() / "Desktop"
    if not base.exists() or not base.is_dir():
        return None
    try:
        entries = list(base.iterdir())
    except Exception:
        return None
    cands = [p for p in entries if p.name.lower().startswith(prefix)]
    if not cands:
        return None
    exact = [p for p in cands if p.stem.lower() == prefix or p.name.lower() == prefix]
    if exact:
        cands = exact
    cands.sort(key=lambda p: (len(p.name), p.name.lower()))
    return cands[0]


def tool_open_app(target: str) -> str:
    """Open an app, file or folder using Windows shell and Start Menu search."""
    target = (target or "").strip().strip('"')
    if not target:
        return "Ошибка: не указано приложение."
    raw_target = target
    alias = APP_ALIASES.get(target.lower())
    if alias:
        target = alias

    # 1) existing file / folder / shortcut
    p = Path(target).expanduser()
    if not p.exists() and not alias:
        _resolved = _resolve_truncated_path(target)
        if _resolved is not None and _resolved.exists():
            target = str(_resolved)
            p = _resolved
            raw_target = target
    if p.exists():
        try:
            if os.name == "nt":
                os.startfile(str(p))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(p)])
            return f"OK: открыл {raw_target}"
        except Exception:
            pass

    # 2) os.startfile by name (uses App Paths / associations)
    if os.name == "nt":
        try:
            os.startfile(target)  # type: ignore[attr-defined]
            return f"OK: запустил {raw_target}"
        except Exception:
            pass
    else:
        try:
            subprocess.Popen([target])
            return f"OK: запустил {raw_target}"
        except Exception:
            pass

    # 3) executable in PATH
    try:
        resolved = shutil.which(target)
        if resolved:
            subprocess.Popen([resolved], shell=False)
            return f"OK: запустил {resolved}"
    except Exception:
        pass

    if os.name == "nt":
        # 4) Start-Process (handles calc, ms-settings:, etc.)
        try:
            completed = subprocess.run(
                ["powershell", "-NoProfile", "-Command", f"Start-Process -FilePath {json_quote(target)}"],
                capture_output=True, text=True, timeout=15, encoding="utf-8", errors="replace",
            )
            if completed.returncode == 0:
                return f"OK: запустил {raw_target}"
        except Exception:
            pass

        # 5) cmd start
        try:
            completed = subprocess.run(
                ["cmd", "/c", "start", "", target],
                capture_output=True, text=True, timeout=15, encoding="utf-8", errors="replace",
            )
            if completed.returncode == 0:
                return f"OK: запустил {raw_target} (через cmd start)"
        except Exception:
            pass

        # 6) Start Menu shortcuts
        try:
            found = _find_start_menu_target(target)
            if not found:
                found = _find_start_menu_target(raw_target)
            if found:
                os.startfile(found)  # type: ignore[attr-defined]
                return f"OK: открыл {found}"
        except Exception:
            pass

        # 7) UWP / Start apps via Get-StartApps
        try:
            name = raw_target.replace("'", "''")
            ps = (
                "$a = Get-StartApps | Where-Object { $_.Name -like '*" + name + "*' } | Select-Object -First 1; "
                "if ($a) { Write-Output $a.AppID }"
            )
            completed = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                capture_output=True, text=True, timeout=20, encoding="utf-8", errors="replace",
            )
            app_id = (completed.stdout or "").strip().splitlines()
            if app_id and app_id[0].strip():
                subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_id[0].strip()}"])
                return f"OK: запустил {raw_target} (Start app)"
        except Exception:
            pass

    # 8) last resort
    try:
        subprocess.Popen(target, shell=True)
        return f"OK: запустил {raw_target}"
    except Exception as e2:
        return (
            f"Ошибка запуска '{raw_target}': {e2}. "
            "Подсказка: используй имя приложения (calc.exe, notepad.exe, msedge.exe) "
            "или полный путь к ярлыку/файлу."
        )


def json_quote(s: str) -> str:
    # simple PowerShell single-quote escaping
    return "'" + s.replace("'", "''") + "'"


def _find_start_menu_target(name: str) -> str | None:
    """Search Start Menu shortcuts for an app by name."""
    if os.name != "nt":
        return None
    name_low = name.lower().replace(".exe", "").replace(".lnk", "").strip()
    if not name_low:
        return None
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        Path.home() / "Desktop",
        Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "Desktop",
    ]
    candidates = []
    for root in roots:
        if not root.exists():
            continue
        try:
            for p in root.rglob("*"):
                if p.suffix.lower() in {".lnk", ".url", ".appref-ms"}:
                    if name_low in p.stem.lower():
                        candidates.append(p)
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda p: (len(p.stem), p.stem.lower()))
    return str(candidates[0])


# ---------------------------------------------------------------------------
# JSON parsing for vision steps
# ---------------------------------------------------------------------------

def _flatten_action(obj: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Normalise a JSON step from the vision model into ``(tool_name, args)``.

    Handles common model variations: ``action``/``tool``/``name``, nested
    action objects, ``args``/``arguments``/``params``/``parameters``, args
    placed at the top level, JSON-string args, spaces/hyphens in tool names.
    """
    if not isinstance(obj, dict) or not obj:
        return None, {}

    raw = obj.get("action") or obj.get("tool") or obj.get("name") or ""
    extra: Any = {}
    if isinstance(raw, dict):
        nested = raw
        raw = nested.get("name") or nested.get("action") or nested.get("tool") or ""
        extra = nested.get("args") or nested.get("arguments") or nested.get("params") or {}
    action = str(raw).strip().lower()
    action = action.replace("-", "_").replace(" ", "_")
    action = action.strip("_")
    if not action:
        return None, {}

    args: Any = None
    for key in ("args", "arguments", "params", "parameters"):
        if key in obj and obj[key] is not None:
            args = obj[key]
            break
    if args is None:
        args = extra
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (json.JSONDecodeError, ValueError):
            args = {}
    if not isinstance(args, dict):
        args = {}

    reserved = {
        "action", "tool", "name", "args", "arguments", "params", "parameters",
        "done", "message", "answer", "summary", "observation", "thought",
        "result", "step", "reasoning",
    }
    if not args:
        top_args = {k: v for k, v in obj.items() if k not in reserved}
        if top_args and action not in {"done", "finish", "final", "answer"}:
            args = top_args

    aliases = {
        "click": "click", "left_click": "click", "mouse_click": "click",
        "double_click": "double_click", "doubleclick": "double_click",
        "right_click": "right_click", "rightclick": "right_click",
        "move_mouse": "move_mouse", "mouse_move": "move_mouse", "move": "move_mouse", "hover": "move_mouse",
        "drag": "drag", "scroll": "scroll",
        "type": "type_text", "type_text": "type_text", "write_text": "type_text",
        "enter_text": "type_text", "input_text": "type_text",
        "press_key": "press_key", "key": "press_key", "press": "press_key",
        "press_hotkey": "press_hotkey", "hotkey": "press_hotkey", "shortcut": "press_hotkey",
        "open_app": "open_app", "launch_app": "open_app", "open_program": "open_app",
        "open_application": "open_app", "start_app": "open_app",
        "open_url": "open_url", "open_website": "open_url", "browse": "open_url",
        "search_web": "search_web", "web_search": "search_web", "google": "search_web",
        "focus_window": "focus_window", "switch_window": "focus_window", "activate_window": "focus_window",
        "run_command": "run_command", "execute_command": "run_command", "shell": "run_command",
        "command": "run_command", "powershell": "run_command",
        "wait": "wait", "sleep": "wait", "pause": "wait",
        "screenshot": "screenshot", "screen_size": "screen_size", "mouse_position": "mouse_position",
        "read_file": "read_file", "write_file": "write_file", "list_dir": "list_dir",
        "clipboard_get": "clipboard_get", "clipboard_set": "clipboard_set",
        "remember_fact": "remember_fact", "get_time": "get_time",
        "open_task_manager": "open_task_manager", "list_processes": "list_processes",
        "kill_process": "kill_process",
    }
    tool = aliases.get(action, action)
    if tool in {"done", "finish", "final", "answer", "stop"}:
        return None, args

    # Common argument-name aliases produced by vision models.
    if tool == "open_app":
        if not args.get("target"):
            args["target"] = args.get("name") or args.get("app") or args.get("program") or args.get("application") or ""
    elif tool == "open_url":
        if not args.get("url"):
            args["url"] = args.get("target") or args.get("link") or args.get("address") or ""
    elif tool == "type_text":
        if "text" not in args:
            args["text"] = args.get("value") or args.get("content") or args.get("input") or ""
    elif tool == "search_web":
        if not args.get("query"):
            args["query"] = args.get("text") or args.get("q") or args.get("search") or ""
    elif tool == "focus_window":
        if not args.get("title"):
            args["title"] = args.get("name") or args.get("window") or ""
    elif tool == "run_command":
        if not args.get("command"):
            args["command"] = args.get("cmd") or args.get("text") or args.get("value") or ""
    elif tool == "press_key":
        if "key" not in args:
            args["key"] = args.get("text") or args.get("value") or ""
    elif tool == "press_hotkey":
        if "keys" not in args:
            args["keys"] = args.get("text") or args.get("hotkey") or args.get("value") or []
    elif tool == "wait":
        if "seconds" not in args:
            args["seconds"] = args.get("value") or args.get("duration") or 0.5
    elif tool == "remember_fact":
        if "text" not in args:
            args["text"] = args.get("fact") or args.get("value") or args.get("content") or ""
    elif tool == "scroll":
        if "amount" not in args:
            args["amount"] = args.get("clicks") or args.get("value") or 1
    elif tool == "drag":
        to = args.get("to")
        to_list = list(to) if isinstance(to, (list, tuple)) else []
        end_x = args.get("end_x") or args.get("x2") or args.get("to_x")
        end_y = args.get("end_y") or args.get("y2") or args.get("to_y")
        if end_x is None and len(to_list) >= 2:
            end_x = to_list[0]
        if end_y is None and len(to_list) >= 2:
            end_y = to_list[1]
        if end_x is not None:
            args["to_x"] = end_x
        if end_y is not None:
            args["to_y"] = end_y

    return tool, args


# ---------------------------------------------------------------------------
# Mouse / keyboard / windows
# ---------------------------------------------------------------------------

def _clamp_to_screen(x: int, y: int) -> tuple[int, int]:
    try:
        import pyautogui  # type: ignore

        w, h = pyautogui.size()
        return max(0, min(int(w) - 1, int(x))), max(0, min(int(h) - 1, int(y)))
    except Exception:
        return int(x), int(y)


# ---------------------------------------------------------------------------
# Ввод мыши «своим курсором»: сообщения окну под точкой, системная мышь
# пользователя НЕ двигается и не захватывается.
#
# Клик/двойной клик/ПКМ/перетаскивание/прокрутка отправляются сообщениями
# WM_MOUSEMOVE / WM_xBUTTONDOWN / WM_xBUTTONUP (и WM_MOUSEWHEEL) прямо окну,
# которое находится под координатой. Перед кликом его корневое окно
# активируется (передний план + фокус в дочерний элемент), чтобы следующий
# ввод текста с клавиатуры попал туда же. Системный курсор остаётся на месте
# у пользователя — на экране действует только отдельный зелёный курсор агента.
# ---------------------------------------------------------------------------
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_LBUTTONDBLCLK = 0x0203
_WM_RBUTTONDOWN = 0x0204
_WM_RBUTTONUP = 0x0205
_WM_RBUTTONDBLCLK = 0x0206
_WM_MBUTTONDOWN = 0x0207
_WM_MBUTTONUP = 0x0208
_WM_MBUTTONDBLCLK = 0x0209
_WM_MOUSEWHEEL = 0x020A
_MK_LBUTTON = 0x0001
_MK_RBUTTON = 0x0002
_MK_MBUTTON = 0x0010
_WHEEL_DELTA = 120

_BTN_MESSAGES = {
    "left": (_WM_LBUTTONDOWN, _WM_LBUTTONUP, _WM_LBUTTONDBLCLK, _MK_LBUTTON),
    "right": (_WM_RBUTTONDOWN, _WM_RBUTTONUP, _WM_RBUTTONDBLCLK, _MK_RBUTTON),
    "middle": (_WM_MBUTTONDOWN, _WM_MBUTTONUP, _WM_MBUTTONDBLCLK, _MK_MBUTTON),
}

if os.name == "nt":
    # Отдельные экземпляры WinDLL: задаём argtypes только здесь и не ломаем чужие вызовы
    # ctypes.windll.user32 (pyautogui/pygetwindow используют свои структуры RECT и т.п.).
    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        _u32.WindowFromPoint.argtypes = [wintypes.POINT]
        _u32.WindowFromPoint.restype = wintypes.HWND
        _u32.ChildWindowFromPointEx.argtypes = [wintypes.HWND, wintypes.POINT, wintypes.UINT]
        _u32.ChildWindowFromPointEx.restype = wintypes.HWND
        _u32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        _u32.ScreenToClient.restype = wintypes.BOOL
        _u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        _u32.PostMessageW.restype = wintypes.BOOL
        _u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        _u32.GetWindowThreadProcessId.restype = wintypes.DWORD
        _u32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        _u32.GetAncestor.restype = wintypes.HWND
        _u32.IsWindowVisible.argtypes = [wintypes.HWND]
        _u32.IsWindowVisible.restype = wintypes.BOOL
        _u32.IsIconic.argtypes = [wintypes.HWND]
        _u32.IsIconic.restype = wintypes.BOOL
        _u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        _u32.GetWindowRect.restype = wintypes.BOOL
        _u32.GetForegroundWindow.restype = wintypes.HWND
        _u32.BringWindowToTop.argtypes = [wintypes.HWND]
        _u32.BringWindowToTop.restype = wintypes.BOOL
        _u32.SetForegroundWindow.argtypes = [wintypes.HWND]
        _u32.SetForegroundWindow.restype = wintypes.BOOL
        _u32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        _u32.AttachThreadInput.restype = wintypes.BOOL
        _u32.SetFocus.argtypes = [wintypes.HWND]
        _u32.SetFocus.restype = wintypes.HWND
        _u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        _u32.ShowWindow.restype = wintypes.BOOL
    except Exception:
        pass


def _lparam(x: int, y: int) -> int:
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def _get_window_pid(hwnd: int) -> int:
    if os.name != "nt":
        return 0
    try:
        pid = wintypes.DWORD(0)
        _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def _get_window_exstyle(hwnd: int) -> int:
    if os.name != "nt":
        return 0
    try:
        fn = _u32.GetWindowLongPtrW
        fn.restype = ctypes.c_longlong
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
        return int(fn(ctypes.c_void_p(hwnd), -20)) & 0xFFFFFFFFFFFFFFFF
    except Exception:
        try:
            return int(_u32.GetWindowLongW(ctypes.c_void_p(hwnd), -20)) & 0xFFFFFFFF
        except Exception:
            return 0


def _class_has_dblclks(hwnd: int) -> bool:
    if os.name != "nt":
        return False
    try:
        fn = _u32.GetClassLongPtrW
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
        style = int(fn(ctypes.c_void_p(hwnd), -26))  # GCL_STYLE
        return bool(style & 0x0008)  # CS_DBLCLKS
    except Exception:
        return False


def _client_point(hwnd: int, x: int, y: int) -> tuple[int, int]:
    if os.name != "nt":
        return int(x), int(y)
    pt = wintypes.POINT(int(x), int(y))
    try:
        _u32.ScreenToClient(hwnd, ctypes.byref(pt))
    except Exception:
        pass
    return int(pt.x), int(pt.y)


def _child_at(top: int, x: int, y: int) -> int:
    """Самое глубокое видимое дочернее окно под экранной точкой (x, y)."""
    hwnd = int(top)
    flags = 0x0001 | 0x0002 | 0x0004  # CWP_SKIPINVISIBLE | CWP_SKIPDISABLED | CWP_SKIPTRANSPARENT
    for _ in range(24):
        cx, cy = _client_point(hwnd, x, y)
        child = int(_u32.ChildWindowFromPointEx(hwnd, wintypes.POINT(cx, cy), flags) or 0)
        if not child or child == hwnd:
            break
        hwnd = child
    return hwnd


def _window_at(x: int, y: int) -> tuple[int, int]:
    """(дочернее окно под точкой, корневое окно). Окна нашего процесса и сквозные пропускаются."""
    if os.name != "nt":
        return 0, 0
    try:
        my_pid = os.getpid()
        hwnd = int(_u32.WindowFromPoint(wintypes.POINT(int(x), int(y))) or 0)
        if hwnd:
            root = int(_u32.GetAncestor(hwnd, 2) or 0)  # GA_ROOT
            if root and _get_window_pid(root) != my_pid and not (_get_window_exstyle(root) & 0x20):
                # WindowFromPoint вернул окно под точкой; углубляемся до самого вложенного элемента
                return _child_at(hwnd, x, y), root
        # Запасной путь: окна верхнего уровня в z-порядке (сверху вниз)
        found: list[int] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(h, _l):
            try:
                h2 = int(h or 0)
                if not h2 or not _u32.IsWindowVisible(h2) or _u32.IsIconic(h2):
                    return True
                if _get_window_pid(h2) == my_pid:
                    return True
                r = wintypes.RECT()
                if not _u32.GetWindowRect(h2, ctypes.byref(r)):
                    return True
                if not (r.left <= x < r.right and r.top <= y < r.bottom):
                    return True
                if _get_window_exstyle(h2) & 0x20:  # WS_EX_TRANSPARENT
                    return True
                found.append(h2)
                return False
            except Exception:
                return True

        _u32.EnumWindows(WNDENUMPROC(_cb), 0)
        if not found:
            return 0, 0
        top = found[0]
        return _child_at(top, x, y), top
    except Exception:
        return 0, 0


def _wait_foreground(top: int, timeout: float = 0.2) -> bool:
    """Дождаться, пока окно `top` реально станет активным (передним планом)."""
    deadline = time.time() + max(0.0, float(timeout))
    while True:
        try:
            if int(_u32.GetForegroundWindow() or 0) == int(top):
                return True
        except Exception:
            pass
        if time.time() >= deadline:
            return False
        time.sleep(0.01)


def _activate_window(top: int, child: int = 0) -> bool:
    """Сделать окно активным (передний план) и передать фокус дочернему элементу — без мыши.

    Возвращает True, если окно `top` действительно стало передним планом.
    Пробуем дважды: SetForegroundWindow из фонового процесса иногда с первого раза
    не срабатывает (foreground lock), и тогда приложение может проигнорировать клик.
    """
    if os.name != "nt" or not top:
        return False
    fg_ok = False
    try:
        if _u32.IsIconic(top):
            _u32.ShowWindow(top, 9)  # SW_RESTORE
        cur_tid = int(_k32.GetCurrentThreadId())
        for _attempt in range(2):
            if int(_u32.GetForegroundWindow() or 0) == int(top):
                fg_ok = True
                break
            fg = int(_u32.GetForegroundWindow() or 0)
            fg_tid = int(_u32.GetWindowThreadProcessId(fg, None) or 0) if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(_u32.AttachThreadInput(cur_tid, fg_tid, True))
            try:
                _u32.BringWindowToTop(top)
                _u32.SetForegroundWindow(top)
            finally:
                if attached:
                    _u32.AttachThreadInput(cur_tid, fg_tid, False)
            if _wait_foreground(top, 0.15):
                fg_ok = True
                break
            time.sleep(0.03)
        if fg_ok:
            # Даём приложению обработать WM_ACTIVATE (перерисовка/смена фокуса),
            # прежде чем слать ему сообщения мыши.
            time.sleep(0.04)
        if child and int(child) != int(top):
            ch_tid = int(_u32.GetWindowThreadProcessId(child, None) or 0)
            attached2 = False
            if ch_tid and ch_tid != cur_tid:
                attached2 = bool(_u32.AttachThreadInput(cur_tid, ch_tid, True))
            try:
                _u32.SetFocus(child)
            finally:
                if attached2:
                    _u32.AttachThreadInput(cur_tid, ch_tid, False)
    except Exception:
        pass
    return fg_ok


def _post(hwnd: int, msg: int, wp: int = 0, lp: int = 0) -> bool:
    if os.name != "nt" or not hwnd:
        return False
    try:
        return bool(_u32.PostMessageW(int(hwnd), int(msg), int(wp), int(lp)))
    except Exception:
        return False


def _post_click(x: int, y: int, button: str = "left", clicks: int = 1) -> tuple[bool, int, int]:
    """Клик сообщениями в точку (x, y). Системный курсор не двигается.

    Порядок: окно под точкой активируется (с ожиданием, что оно действительно стало
    передним планом), затем в самый вложенный элемент уходят WM_MOUSEMOVE → вниз →
    пауза → вверх. Если сообщения не удалось доставить (например, окно отвечает
    отказом), окно под точкой ищем заново и пробуем ещё раз.
    """
    if os.name != "nt":
        return False, 0, 0
    down, up, dbl, mk = _BTN_MESSAGES.get(button, _BTN_MESSAGES["left"])
    for attempt in range(2):
        child, top = _window_at(x, y)
        if not top or not child:
            return False, 0, 0
        _activate_window(top, child)
        cx, cy = _client_point(child, x, y)
        lp = _lparam(cx, cy)
        _post(child, _WM_MOUSEMOVE, 0, lp)
        time.sleep(0.015)
        ok_down = _post(child, down, mk, lp)
        time.sleep(0.03)
        ok_up = _post(child, up, 0, lp)
        if ok_down and ok_up:
            if clicks >= 2:
                time.sleep(0.06)
                if _class_has_dblclks(child):
                    _post(child, dbl, mk, lp)
                    time.sleep(0.03)
                    _post(child, up, 0, lp)
                else:
                    _post(child, down, mk, lp)
                    time.sleep(0.03)
                    _post(child, up, 0, lp)
            if clicks >= 3:
                time.sleep(0.06)
                _post(child, down, mk, lp)
                time.sleep(0.03)
                _post(child, up, 0, lp)
            return True, child, top
        time.sleep(0.05)
    return False, child, top


def _post_hover(x: int, y: int) -> bool:
    child, top = _window_at(x, y)
    if not top or not child:
        return False
    cx, cy = _client_point(child, x, y)
    return _post(child, _WM_MOUSEMOVE, 0, _lparam(cx, cy))


def _post_wheel(amount: int, x: int, y: int) -> bool:
    """Прокрутка колесом в точку (x, y) сообщением WM_MOUSEWHEEL."""
    child, top = _window_at(x, y)
    if not top or not child:
        return False
    delta = int(amount) * _WHEEL_DELTA
    wp = ((delta & 0xFFFF) << 16)
    return _post(child, _WM_MOUSEWHEEL, wp, _lparam(x, y))


def tool_click(x: Any, y: Any, button: str = "left", clicks: int = 1, duration: float | None = None) -> str:
    try:
        x, y = _clamp_to_screen(_as_int(x), _as_int(y))
        button = str(button or "left").lower().strip()
        if button not in {"left", "right", "middle"}:
            button = "left"
        clicks = max(1, min(3, _as_int(clicks, 1)))
        # Отдельный курсор агента показывает клик; системная мышь пользователя не трогается.
        agent_cursor.click(x, y, button)
        ok, _child, _top = _post_click(x, y, button=button, clicks=clicks)
        if not ok:
            if not _top:
                return f"Ошибка клика: под точкой ({x}, {y}) не найдено окно"
            return f"Ошибка клика: окно под точкой ({x}, {y}) не приняло сообщение мыши (попробуй клавиатуру или focus_window)"
        return f"OK: {'двойной ' if clicks == 2 else ''}клик {button} в ({x}, {y})"
    except Exception as e:
        return f"Ошибка клика: {e}"


def tool_mouse_move(x: Any, y: Any, duration: float | None = None) -> str:
    try:
        x, y = _clamp_to_screen(_as_int(x), _as_int(y))
        # Двигается ТОЛЬКО отдельный курсор агента; системная мышь пользователя не трогается.
        agent_cursor.move(x, y)
        _post_hover(x, y)
        return f"OK: курсор агента перемещён в ({x}, {y})"
    except Exception as e:
        return f"Ошибка перемещения курсора агента: {e}"


def tool_drag(x: Any, y: Any, to_x: Any, to_y: Any, duration: float = 0.5, button: str = "left") -> str:
    x, y = _clamp_to_screen(_as_int(x), _as_int(y))
    to_x, to_y = _clamp_to_screen(_as_int(to_x), _as_int(to_y))
    button = str(button or "left").lower().strip()
    if button not in {"left", "right", "middle"}:
        button = "left"
    dur = max(0.15, min(3.0, _as_float(duration, 0.5)))
    agent_cursor.move(x, y)
    child, top = _window_at(x, y)
    if not top or not child:
        return f"Ошибка перетаскивания: под точкой ({x}, {y}) не найдено окно"
    _activate_window(top, child)
    down, up, _dbl, mk = _BTN_MESSAGES.get(button, _BTN_MESSAGES["left"])
    sx, sy = _client_point(child, x, y)
    _post(child, _WM_MOUSEMOVE, 0, _lparam(sx, sy))
    time.sleep(0.02)
    _post(child, down, mk, _lparam(sx, sy))
    time.sleep(0.06)
    steps = max(6, min(40, int(round(dur / 0.03))))
    step_dt = dur / steps
    for i in range(1, steps + 1):
        t = i / float(steps)
        cx = int(round(x + (to_x - x) * t))
        cy = int(round(y + (to_y - y) * t))
        ccx, ccy = _client_point(child, cx, cy)
        _post(child, _WM_MOUSEMOVE, mk, _lparam(ccx, ccy))
        agent_cursor.move(cx, cy)
        time.sleep(step_dt)
    ex, ey = _client_point(child, to_x, to_y)
    _post(child, up, 0, _lparam(ex, ey))
    time.sleep(0.03)
    return f"OK: перетащил из ({x}, {y}) в ({to_x}, {to_y})"


def tool_scroll(amount: Any, x: Any = None, y: Any = None) -> str:
    try:
        clicks = max(-60, min(60, _as_int(amount)))
        if clicks == 0:
            clicks = 1
        sx: int | None = None
        sy: int | None = None
        if x is not None and y is not None:
            sx, sy = _clamp_to_screen(_as_int(x), _as_int(y))
        else:
            pos = agent_cursor.get_pos()
            if pos is not None and agent_cursor.is_visible():
                sx, sy = pos
            else:
                real = _get_real_cursor_pos()
                if real is not None:
                    sx, sy = real
        if sx is None or sy is None:
            sx, sy = 0, 0
        agent_cursor.move(sx, sy)
        ok = _post_wheel(clicks, sx, sy)
        if not ok:
            return f"Ошибка прокрутки: под точкой ({sx}, {sy}) не найдено окно"
        direction = "вверх" if clicks > 0 else "вниз"
        return f"OK: прокрутка {direction} на {abs(clicks)}"
    except Exception as e:
        return f"Ошибка прокрутки: {e}"


KEY_ALIASES: dict[str, str] = {
    "control": "ctrl", "ctl": "ctrl",
    "escape": "esc", "return": "enter", "del": "delete",
    "windows": "win", "window": "win", "meta": "win", "super": "win", "cmd": "win", "command": "win",
    "pgup": "pageup", "page_up": "pageup", "pgdn": "pagedown", "page_down": "pagedown",
    "spacebar": "space", "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    "back_space": "backspace", "bksp": "backspace", "prtsc": "printscreen", "print": "printscreen",
    "plus": "+", "minus": "-", "comma": ",", "period": ".", "dot": ".",
    "slash": "/", "backslash": "\\", "semicolon": ";", "quote": "'", "grave": "`",
    "leftbracket": "[", "rightbracket": "]", "left_bracket": "[", "right_bracket": "]",
    "capslock": "capslock", "scrolllock": "scrolllock", "numlock": "numlock",
    "insert": "insert", "ins": "insert", "home": "home", "end": "end",
}


def _normalize_key(key: str) -> str:
    k = str(key or "").strip().strip("'\"")
    low = k.lower()
    if low in KEY_ALIASES:
        return KEY_ALIASES[low]
    if len(k) == 1:
        return k.lower()
    return low


def _split_keys(keys: Any) -> list[str]:
    raw: list[str] = []
    if isinstance(keys, (list, tuple)):
        for item in keys:
            raw.extend(str(item).replace("+", " ").split())
    else:
        raw = str(keys or "").replace("+", " ").split()
    # allow "ctrl shift s" and single names; restore lone "+" not supported
    out = [_normalize_key(k) for k in raw if k.strip()]
    return [k for k in out if k]


def tool_type_text(text: str, press_enter: bool = False) -> str:
    try:
        text = "" if text is None else str(text)
        if text:
            # Текст от 16 знаков и многострочный вставляем атомарно через Ctrl+V: замер на этом ПК
            # показал, что посимвольный SendInput в Блокнот Windows 11 (RichEditD2DPT) даже с паузой
            # 2 мс искажает строки («ооооо…», «……»), а вставка даёт точный текст за ~0,5 с.
            # Для совсем коротких строк — посимвольный Unicode-SendInput с паузой 20 мс.
            ok = False
            prefer_paste = os.name == "nt" and (len(text) >= 16 or "\n" in text or "\r" in text)
            if prefer_paste:
                try:
                    ok = _paste_unicode(text)
                except Exception:
                    ok = False
            if not ok and os.name == "nt":
                ok = _send_unicode_text(text)
            if not ok:
                try:
                    ok = _paste_unicode(text)
                except Exception:
                    ok = False
            if not ok:
                import pyautogui  # type: ignore

                pyautogui.FAILSAFE = True
                pyautogui.write(text, interval=0.012)
        msg = f"OK: набрал текст ({len(text)} символов)" if text else "OK: текст пустой"
        if press_enter:
            time.sleep(0.15)
            if not (os.name == "nt" and _press_vk(0x0D)):
                import pyautogui  # type: ignore

                pyautogui.press("enter")
            msg += ", нажал Enter"
        return msg
    except Exception as e:
        return f"Ошибка ввода текста: {e}"


_clip_guard = threading.Lock()
_clip_pending_old: str | None = None
_clip_pending_text: str | None = None
_clip_gen = 0


def _restore_clipboard_later(old: str, text: str, delay: float) -> None:
    """Вернуть буфер обмена пользователю в фоновом потоке, не задерживая шаг агента.

    Восстанавливаем только если в буфере всё ещё наш вставленный текст: если пользователь
    или следующий шаг уже положили что-то своё, чужое содержимое не перетираем.
    При нескольких быстрых вставках подряд запоминаем исходный буфер и возвращаем именно его.
    """
    global _clip_pending_old, _clip_pending_text, _clip_gen
    with _clip_guard:
        if _clip_pending_text is None:
            _clip_pending_old = old
        _clip_pending_text = text
        _clip_gen += 1
        gen = _clip_gen
        orig = _clip_pending_old

    def _worker() -> None:
        global _clip_pending_old, _clip_pending_text
        try:
            time.sleep(max(0.0, float(delay)))
            import pyperclip  # type: ignore

            with _clip_guard:
                if gen != _clip_gen:
                    return  # более свежая вставка ещё идёт — вернёт буфер её поток
                cur = pyperclip.paste()
                _clip_pending_old = None
                _clip_pending_text = None
                same = cur.replace("\r\n", "\n") == text.replace("\r\n", "\n")
                if same and orig is not None:
                    pyperclip.copy(orig)
        except Exception:
            with _clip_guard:
                if gen == _clip_gen:
                    _clip_pending_old = None
                    _clip_pending_text = None

    threading.Thread(target=_worker, name="fp-clipboard-restore", daemon=True).start()


def _paste_unicode(text: str) -> bool:
    """Вставить текст из буфера обмена через Ctrl+V (VK-коды, работает в любой раскладке).

    Возвращает True, если Ctrl+V был отправлен. Буфер пользователя восстанавливается в фоне
    после паузы, достаточной для того, чтобы приложение успело прочитать данные для длинного
    текста, — шаг агента эту паузу не ждёт (замер на этом ПК: было ~0,58 с на вставку,
    стало ~0,13 с, текст в Блокноте совпадает посимвольно).
    """
    import pyperclip  # type: ignore

    old = None
    try:
        old = pyperclip.paste()
    except Exception:
        old = None
    pyperclip.copy(text)
    time.sleep(0.04)
    ok = False
    try:
        if os.name == "nt":
            ok = _press_combo([0x11, 0x56], hold=0.05)  # Ctrl+V
        if not ok:
            import pyautogui  # type: ignore

            pyautogui.hotkey("ctrl", "v")
            ok = True
    finally:
        # restore clipboard best-effort, не блокируя вызывающий код
        if old is not None and old != text:
            _restore_clipboard_later(old, text, 0.6 if len(text) > 200 else 0.35)
    return ok


def tool_press_key(key: Any) -> str:
    try:
        raw = str(key or "").strip()
        if "+" in raw and len(raw) > 1:
            return tool_press_hotkey(raw)
        k = _normalize_key(raw)
        if not k:
            return "Ошибка: не указана клавиша."
        if os.name == "nt":
            vk = _vk_for_key(k)
            if vk is not None and _press_vk(vk):
                return f"OK: нажал {k}"
            if len(k) == 1 and _send_unicode_text(k):
                return f"OK: нажал {k}"
        import pyautogui  # type: ignore

        pyautogui.press(k)
        return f"OK: нажал {k}"
    except Exception as e:
        return f"Ошибка нажатия клавиши: {e}"


def tool_press_hotkey(keys: Any) -> str:
    try:
        parsed = _split_keys(keys)
        if not parsed:
            return "Ошибка: не указаны клавиши."
        if os.name == "nt":
            vks: list[int] = []
            mapped = True
            for k in parsed:
                vk = _vk_for_key(k)
                if vk is None:
                    mapped = False
                    break
                vks.append(vk)
            if mapped and vks and _press_combo(vks):
                return "OK: нажал " + "+".join(parsed)
        import pyautogui  # type: ignore

        pyautogui.hotkey(*parsed)
        return "OK: нажал " + "+".join(parsed)
    except Exception as e:
        return f"Ошибка hotkey: {e}"


def tool_wait(seconds: Any) -> str:
    try:
        s = max(0.0, min(15.0, _as_float(seconds, 0.5)))
        time.sleep(s)
        return f"OK: подождал {s:.1f} с"
    except Exception as e:
        return f"Ошибка ожидания: {e}"


def tool_screen_size() -> str:
    try:
        import pyautogui  # type: ignore

        w, h = pyautogui.size()
        return f"Размер экрана: {w}x{h}"
    except Exception as e:
        return f"Ошибка: {e}"


def tool_list_windows() -> str:
    try:
        import pygetwindow as gw  # type: ignore

        seen: set[str] = set()
        lines: list[str] = []
        for w in gw.getAllWindows():
            title = (w.title or "").strip()
            if not title or title in seen:
                continue
            try:
                if not w.visible:
                    continue
            except Exception:
                pass
            seen.add(title)
            try:
                pos = f"({w.left},{w.top}) {w.width}x{w.height}"
            except Exception:
                pos = ""
            mark = " [min]" if getattr(w, "isMinimized", False) else ""
            lines.append(f"- {title} {pos}{mark}".strip())
            if len(lines) >= 40:
                break
        if not lines:
            return "Открытых окон не найдено."
        return "Открытые окна:\n" + "\n".join(lines)
    except Exception as e:
        return f"Ошибка списка окон: {e}"


def tool_focus_window(title: str) -> str:
    try:
        import pygetwindow as gw  # type: ignore

        title = (title or "").strip()
        if not title:
            return "Ошибка: не указано название окна."
        wins = [w for w in gw.getAllWindows() if title.lower() in (w.title or "").lower()]
        if not wins:
            return f"Окно с '{title}' не найдено. {tool_list_windows()}"
        wins.sort(key=lambda w: len(w.title or ""))
        w = wins[0]
        try:
            if w.isMinimized:
                w.restore()
        except Exception:
            pass
        activated = False
        try:
            w.activate()
            activated = True
        except Exception:
            pass
        if os.name == "nt":
            try:
                import ctypes

                hwnd = int(getattr(w, "_hWnd", 0) or 0)
                if hwnd:
                    ctypes.windll.user32.ShowWindow(ctypes.c_void_p(hwnd), 9)  # SW_RESTORE
                    ctypes.windll.user32.SetForegroundWindow(ctypes.c_void_p(hwnd))
                    activated = True
            except Exception:
                pass
        return f"OK: активировал окно '{w.title}'" if activated else f"Не удалось активировать '{w.title}'"
    except Exception as e:
        return f"Ошибка фокуса окна: {e}"


def tool_screenshot(path: str | None = None) -> str:
    try:
        import pyautogui  # type: ignore

        img = pyautogui.screenshot()
        if not path:
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            out = Path.home() / "Pictures" / f"freedompilot_screenshot_{ts}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            path = str(out)
        else:
            out = Path(path).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            path = str(out)
        img.save(path)
        return f"OK: скриншот сохранён в {path}"
    except Exception as e:
        return f"Ошибка скриншота: {e}"


def tool_get_time() -> str:
    now = dt.datetime.now()
    return now.strftime("Сейчас: %Y-%m-%d %H:%M:%S (%A)")


def tool_clipboard_get() -> str:
    try:
        import pyperclip  # type: ignore

        text = pyperclip.paste()
        if len(text) > 4000:
            text = text[:4000] + "\n... (обрезано)"
        return text or "(буфер обмена пуст)"
    except Exception as e:
        return f"Ошибка чтения буфера: {e}"


def tool_clipboard_set(text: str) -> str:
    try:
        import pyperclip  # type: ignore

        pyperclip.copy(str(text))
        return f"OK: скопировано в буфер ({len(str(text))} символов)"
    except Exception as e:
        return f"Ошибка записи в буфер: {e}"


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------

def tool_open_task_manager() -> str:
    try:
        subprocess.Popen(["taskmgr"])  # Windows
        return "OK: открыл Диспетчер задач"
    except Exception as e:
        return f"Ошибка открытия Диспетчера задач: {e}"


def tool_list_processes(filter_name: str = "", top: int = 30) -> str:
    try:
        top_n = max(1, min(_as_int(top, 30), 100))
        if filter_name:
            safe = filter_name.replace("'", "''")
            ps = (
                f"Get-Process -Name '*{safe}*' -ErrorAction SilentlyContinue | "
                "Sort-Object CPU -Descending | "
                f"Select-Object -First {top_n} Id,ProcessName,CPU,WorkingSet | "
                "Format-Table -AutoSize"
            )
        else:
            ps = (
                "Get-Process | Sort-Object CPU -Descending | "
                f"Select-Object -First {top_n} Id,ProcessName,CPU,WorkingSet | "
                "Format-Table -AutoSize"
            )
        return tool_run_command(ps, timeout=30)
    except Exception as e:
        return f"Ошибка списка процессов: {e}"


def tool_kill_process(name: str = "", pid: int | None = None) -> str:
    try:
        if pid:
            cmd = f"Stop-Process -Id {int(pid)} -Force -ErrorAction Stop; 'OK'"
            return tool_run_command(cmd, timeout=20)
        if name:
            safe = name.replace("'", "''")
            cmd = f"Stop-Process -Name '{safe}' -Force -ErrorAction Stop; 'OK'"
            return tool_run_command(cmd, timeout=20)
        return "Ошибка: укажи name или pid."
    except Exception as e:
        return f"Ошибка завершения процесса: {e}"


# ---------------------------------------------------------------------------
# Registry used by the agents
# ---------------------------------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "run_command",
        "description": "Выполнить команду PowerShell на компьютере пользователя (файлы, система, поиск).",
        "args": {"command": "string (обязательно)", "cwd": "string (опционально)", "timeout": "int секунд (опционально)"},
    },
    {
        "name": "read_file",
        "description": "Прочитать текстовый файл.",
        "args": {"path": "string"},
    },
    {
        "name": "write_file",
        "description": "Создать или перезаписать текстовый файл, в том числе программу/скрипт (.py и т.п.); создаёт папки при необходимости.",
        "args": {"path": "string", "content": "string"},
    },
    {
        "name": "list_dir",
        "description": "Показать содержимое папки.",
        "args": {"path": "string (по умолчанию '.')"},
    },
    {
        "name": "open_url",
        "description": "Открыть URL в браузере по умолчанию.",
        "args": {"url": "string"},
    },
    {
        "name": "search_web",
        "description": "Найти запрос в интернете (открывает поиск в браузере).",
        "args": {"query": "string"},
    },
    {
        "name": "open_app",
        "description": "Открыть приложение, файл или папку (например calc.exe, notepad.exe, msedge.exe).",
        "args": {"target": "string"},
    },
    {
        "name": "click",
        "description": "Кликнуть мышью по координатам экрана (плавно наводит курсор).",
        "args": {"x": "int", "y": "int", "button": "left|right (опц.)", "clicks": "int (опц.)"},
    },
    {
        "name": "double_click",
        "description": "Двойной клик мышью по координатам.",
        "args": {"x": "int", "y": "int"},
    },
    {
        "name": "right_click",
        "description": "Правый клик мышью по координатам.",
        "args": {"x": "int", "y": "int"},
    },
    {
        "name": "move_mouse",
        "description": "Переместить курсор мыши.",
        "args": {"x": "int", "y": "int"},
    },
    {
        "name": "drag",
        "description": "Перетащить мышью из одной точки в другую.",
        "args": {"x": "int", "y": "int", "to_x": "int", "to_y": "int", "duration": "float (опц.)"},
    },
    {
        "name": "scroll",
        "description": "Прокрутить колесо мыши. amount>0 — вверх, amount<0 — вниз.",
        "args": {"amount": "int", "x": "int (опц.)", "y": "int (опц.)"},
    },
    {
        "name": "type_text",
        "description": "Набрать текст в активном окне (поддерживает русский и любой Unicode).",
        "args": {"text": "string", "press_enter": "bool (опц.)"},
    },
    {
        "name": "press_key",
        "description": "Нажать одну клавишу (enter, esc, tab, up, down, f5, win, ...).",
        "args": {"key": "string"},
    },
    {
        "name": "press_hotkey",
        "description": "Нажать сочетание клавиш (например ['ctrl','s'] или 'ctrl+c').",
        "args": {"keys": "list[string] | string"},
    },
    {
        "name": "wait",
        "description": "Подождать указанное число секунд (пока интерфейс загружается).",
        "args": {"seconds": "float"},
    },
    {
        "name": "list_windows",
        "description": "Показать список открытых окон.",
        "args": {},
    },
    {
        "name": "focus_window",
        "description": "Переключиться на окно по части его заголовка.",
        "args": {"title": "string"},
    },
    {
        "name": "screenshot",
        "description": "Сделать скриншот экрана и сохранить в файл.",
        "args": {"path": "string (опционально)"},
    },
    {
        "name": "screen_size",
        "description": "Узнать размер экрана.",
        "args": {},
    },
    {
        "name": "get_time",
        "description": "Получить текущее время и дату.",
        "args": {},
    },
    {
        "name": "clipboard_get",
        "description": "Прочитать текст из буфера обмена.",
        "args": {},
    },
    {
        "name": "clipboard_set",
        "description": "Скопировать текст в буфер обмена.",
        "args": {"text": "string"},
    },
    {
        "name": "remember_fact",
        "description": "Сохранить полезный факт о пользователе/предпочтениях/проекте в долговременную память.",
        "args": {"text": "string"},
    },
    {
        "name": "show_memory",
        "description": "Показать сохранённые факты из долговременной памяти.",
        "args": {},
    },
    {
        "name": "open_task_manager",
        "description": "Открыть Диспетчер задач Windows.",
        "args": {},
    },
    {
        "name": "list_processes",
        "description": "Показать список процессов (можно фильтровать по имени).",
        "args": {"filter_name": "string (опционально)", "top": "int (опционально)"},
    },
    {
        "name": "kill_process",
        "description": "Завершить процесс по имени или PID. Использовать осторожно.",
        "args": {"name": "string (опционально)", "pid": "int (опционально)"},
    },
]

TOOL_NAMES: set[str] = {t["name"] for t in TOOL_SPECS}

# Compact subset shown to the vision computer-use model
VISION_TOOL_NAMES: list[str] = [
    "click", "double_click", "right_click", "move_mouse", "drag", "scroll",
    "type_text", "press_key", "press_hotkey", "wait",
    "open_app", "open_url", "list_windows", "focus_window",
    "run_command", "read_file", "write_file", "list_dir", "search_web",
    "clipboard_get", "clipboard_set", "remember_fact", "get_time",
]

TOOL_SPECS_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOL_SPECS}


def execute_tool(name: str, args: dict[str, Any], *, on_event: Callable | None = None) -> str:
    args = args or {}
    try:
        if name == "run_command":
            return tool_run_command(
                command=str(args.get("command", "")),
                cwd=args.get("cwd"),
                timeout=_as_int(args.get("timeout", 60), 60),
            )
        if name == "read_file":
            return tool_read_file(str(args.get("path", "")))
        if name == "write_file":
            return tool_write_file(str(args.get("path", "")), str(args.get("content", "")))
        if name == "list_dir":
            return tool_list_dir(str(args.get("path", ".")))
        if name == "open_url":
            return tool_open_url(str(args.get("url", "")))
        if name == "search_web":
            return tool_search_web(str(args.get("query", "")))
        if name == "open_app":
            return tool_open_app(str(args.get("target", args.get("name", ""))))
        if name in {"click", "mouse_click"}:
            if "x" not in args or "y" not in args:
                return "Ошибка: нужны координаты x и y."
            return tool_click(
                args.get("x"), args.get("y"),
                button=str(args.get("button", "left")),
                clicks=_as_int(args.get("clicks", 1), 1),
            )
        if name == "double_click":
            if "x" not in args or "y" not in args:
                return "Ошибка: нужны координаты x и y."
            return tool_click(args.get("x"), args.get("y"), button=str(args.get("button", "left")), clicks=2)
        if name == "right_click":
            if "x" not in args or "y" not in args:
                return "Ошибка: нужны координаты x и y."
            return tool_click(args.get("x"), args.get("y"), button="right", clicks=1)
        if name in {"move_mouse", "mouse_move"}:
            if "x" not in args or "y" not in args:
                return "Ошибка: нужны координаты x и y."
            return tool_mouse_move(args.get("x"), args.get("y"))
        if name == "drag":
            if "x" not in args or "y" not in args or "to_x" not in args or "to_y" not in args:
                return "Ошибка: нужны координаты x, y, to_x, to_y."
            return tool_drag(args.get("x"), args.get("y"), args.get("to_x"), args.get("to_y"),
                             duration=_as_float(args.get("duration", 0.5), 0.5),
                             button=str(args.get("button", "left")))
        if name == "scroll":
            return tool_scroll(args.get("amount", 1), args.get("x"), args.get("y"))
        if name == "type_text":
            return tool_type_text(str(args.get("text", "")), press_enter=bool(args.get("press_enter", False)))
        if name == "press_key":
            return tool_press_key(args.get("key", args.get("text", "")))
        if name == "press_hotkey":
            return tool_press_hotkey(args.get("keys", []))
        if name == "wait":
            return tool_wait(args.get("seconds", 0.5))
        if name == "screenshot":
            return tool_screenshot(args.get("path"))
        if name in {"screen_size", "mouse_position", "get_time"}:
            if name == "screen_size":
                return tool_screen_size()
            if name == "get_time":
                return tool_get_time()
            pos = agent_cursor.get_pos()
            if pos is not None and agent_cursor.is_visible():
                return f"Курсор агента в ({pos[0]}, {pos[1]})"
            import pyautogui  # type: ignore

            pos = pyautogui.position()
            return f"Курсор в ({pos.x}, {pos.y})"
        if name == "clipboard_get":
            return tool_clipboard_get()
        if name == "clipboard_set":
            return tool_clipboard_set(str(args.get("text", "")))
        if name == "remember_fact":
            return add_fact(str(args.get("text", "")))
        if name == "show_memory":
            facts = get_facts()
            if not facts:
                return "Память пуста."
            return "Сохранённые факты:\n" + "\n".join(f"- {f}" for f in facts)
        if name == "clear_memory":
            clear_memory()
            return "Память очищена."
        if name == "open_task_manager":
            return tool_open_task_manager()
        if name == "list_processes":
            return tool_list_processes(str(args.get("filter_name", "")), _as_int(args.get("top", 30), 30))
        if name == "kill_process":
            pid = args.get("pid")
            return tool_kill_process(str(args.get("name", "")), _as_int(pid) if pid not in (None, "") else None)
        if name == "list_windows":
            return tool_list_windows()
        if name == "focus_window":
            return tool_focus_window(str(args.get("title", args.get("name", ""))))
        return f"Ошибка: неизвестный инструмент '{name}'"
    except Exception as e:
        return f"Ошибка инструмента {name}: {e}"

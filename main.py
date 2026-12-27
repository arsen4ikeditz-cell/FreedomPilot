from __future__ import annotations

import argparse
import os
import sys
import threading

from freedompilot.agent import Agent
from freedompilot.config import (
    CLOUD_PRESETS,
    CONFIG,
    apply_cloud_config,
    apply_local_brain,
    apply_saved_settings,
    cloud_preset,
    normalize_cloud_provider,
    normalize_vision_provider,
    save_settings,
)
from freedompilot.llm import (
    LLMError,
    active_brain_model,
    active_brain_provider,
    brain_status_line,
    check_brain,
    cloud_setup_hint,
    detect_provider_for_model,
    effective_cloud_vision_model,
    has_cloud_key,
    is_cloud_vision_name,
    is_local_ollama_name,
    list_brain_models,
    resolve_vision_model,
)
from freedompilot.tts import TTS


_WIZARD_PROVIDERS = ("openai", "openrouter", "gemini", "groq", "gigachat", "custom", "aistudio", "ovhcloud")


def _can_prompt() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty()) and os.environ.get("FREEDOMPILOT_NO_WIZARD", "0") != "1"
    except Exception:
        return False


def _ask(prompt: str, default: str = "") -> str:
    val = input(prompt).strip()
    return val or default


def _ask_secret(prompt: str) -> str:
    try:
        import getpass
        return getpass.getpass(prompt).strip()
    except Exception:
        return input(prompt).strip()


def run_brain_wizard(force: bool = False) -> bool:
    """Interactive cloud brain setup. Never echoes the API key.

    Returns True when the configuration was saved.
    """
    if not sys.stdin or not sys.stdin.isatty():
        if force:
            print("[Мозг] Мастер настройки требует интерактивной консоли (запустите run.bat --setup-brain).")
        else:
            print("[Мозг] " + cloud_setup_hint())
        return False

    print()
    print("=" * 66)
    print("  Настройка ОБЛАЧНОГО МОЗГА FreedomPilot (OpenAI-совместимый API)")
    print("=" * 66)
    if has_cloud_key():
        print(f"  Сейчас: {brain_status_line()}")
    print("  Ключ вводится скрыто и сохраняется только в freedompilot_settings.json.")
    print()
    for i, key in enumerate(_WIZARD_PROVIDERS, 1):
        p = CLOUD_PRESETS[key]
        print(f"  {i}) {p['title']} — модель {p['model']}")
        if p.get("key_url"):
            print(f"     ключ: {p['key_url']}")
        if p.get("note"):
            print(f"     {p['note']}")
    print("  0) Пропустить (настроить позже: /brain key <КЛЮЧ> или run.bat --setup-brain)")
    print("     Локальная Ollama без облака: run.bat --brain-provider ollama")
    print()

    try:
        choice = _ask("Выберите провайдера [1]: ", "1")
        mapping = {"1": "openai", "2": "openrouter", "3": "gemini", "4": "groq", "5": "gigachat", "6": "custom", "7": "aistudio", "8": "ovhcloud", "0": None}
        if choice not in mapping:
            print("[Мозг] Неверный выбор — настройка не изменена.")
            return False
        provider = mapping[choice]
        if provider is None:
            print("[Мозг] Настройка пропущена.")
            return False
        preset = CLOUD_PRESETS[provider]
        base_url = preset["base_url"]
        model = preset["model"]
        keyless = str(preset.get("keyless", "")).strip() == "1"
        if provider == "custom":
            base_url = _ask(f"Base URL [{preset['base_url']}]: ", preset["base_url"])
            if not base_url.startswith(("http://", "https://")):
                print("[Мозг] URL должен начинаться с http:// или https:// — настройка не изменена.")
                return False
            model = _ask(f"Модель (должна поддерживать изображения) [{preset['model']}]: ", preset["model"])
        print()
        key = "" if keyless else _ask_secret("API-ключ (Enter — пропустить): ")
    except (EOFError, KeyboardInterrupt):
        print("\n[Мозг] Настройка отменена.")
        return False

    if not key and not keyless:
        print("[Мозг] Ключ не введён — настройка не сохранена.")
        return False

    apply_cloud_config(
        provider=provider,
        api_key=key or None,
        base_url=base_url,
        model=model,
        reset_vision=True,
        save=True,
    )
    print(f"[ok] Облачный мозг настроен: {cloud_preset()['title']} · {active_brain_model()}")
    print(f"     API: {CONFIG.openai_base_url}")
    print("     Ключ сохранён (не отображается). Проверка: run.bat --brain-status")
    print()
    return True


def _brain_usage() -> str:
    return (
        "Использование: /brain | /brain setup | /brain key <КЛЮЧ> | "
        "/brain provider openai|openrouter|gemini|groq|gigachat|aistudio|custom|local | /brain model <имя> | "
        "/brain url <URL> | /brain local|cloud"
    )


def handle_brain_command(user: str) -> tuple[bool, str | None]:
    rest = user.strip()[6:].strip()
    sub, _, arg = rest.partition(" ")
    sub = sub.lower().strip()
    arg = arg.strip()

    if not sub or sub in {"status", "статус"}:
        extra = f"\n[brain] {brain_status_line()}"
        if active_brain_provider() == "openai" and not has_cloud_key():
            extra += "\n[brain] Ключ не задан — выполните: /brain key <КЛЮЧ> или /brain setup"
        return True, extra.strip() + "\n" + _brain_usage()
    if sub in {"setup", "wizard", "мастер"}:
        changed = run_brain_wizard(force=True)
        if changed:
            return True, f"[ok] Настройка сохранена: {brain_status_line()}"
        return True, "[brain] Настройка не изменена."
    if sub in {"key", "api-key", "ключ"}:
        if not arg:
            return True, "[brain] Использование: /brain key <API_KEY>"
        apply_cloud_config(api_key=arg, save=True)
        return True, "[ok] API-ключ облачного мозга сохранён (не отображается). " + brain_status_line()
    if sub in {"provider", "провайдер"}:
        name = arg.lower().strip()
        if name in {"local", "ollama", "локально"}:
            apply_local_brain(save=True)
            return True, (f"[ok] Мозг локальный: Ollama · {active_brain_model()}; зрение: {CONFIG.vision_model}. "
                          f"Если модели нет: ollama pull {CONFIG.vision_model}")
        if name in {"cloud", "облако"}:
            apply_cloud_config(reset_vision=True, save=True)
            extra = "" if has_cloud_key() else "\n[brain] Ключ не задан — выполните: /brain key <КЛЮЧ>"
            return True, f"[ok] Мозг облачный: {brain_status_line()}\n[brain] API: {CONFIG.openai_base_url}{extra}"
        known = {
            "openai", "openrouter", "gemini", "google", "groq", "gigachat", "giga", "sber", "сбер",
            "aistudio", "ai-studio", "omni", "gigachat-omni", "giga-omni",
            "custom", "openai-compatible", "compatible",
        }
        if name not in known:
            return True, "[brain] " + _brain_usage()
        normalized = normalize_cloud_provider(name)
        apply_cloud_config(provider=normalized, reset_vision=True, save=True)
        extra = "" if has_cloud_key() else "\n[brain] Ключ не задан — выполните: /brain key <КЛЮЧ>"
        return True, f"[ok] Облачный мозг: {brain_status_line()}\n[brain] API: {CONFIG.openai_base_url}{extra}"
    if sub in {"local", "ollama", "локально"}:
        apply_local_brain(save=True)
        return True, (f"[ok] Мозг локальный: Ollama · {active_brain_model()}; зрение: {CONFIG.vision_model}. "
                      f"Если модели нет: ollama pull {CONFIG.vision_model}")
    if sub in {"cloud", "облако"}:
        apply_cloud_config(reset_vision=True, save=True)
        extra = "" if has_cloud_key() else "\n[brain] Ключ не задан — выполните: /brain key <КЛЮЧ>"
        return True, f"[ok] Мозг облачный: {brain_status_line()}\n[brain] API: {CONFIG.openai_base_url}{extra}"
    if sub in {"model", "модель"}:
        if not arg:
            return True, f"[brain] Текущая модель: {active_brain_model()} ({brain_status_line()})"
        if active_brain_provider() == "openai":
            old = CONFIG.openai_model
            CONFIG.openai_model = arg
            if CONFIG.vision_model and CONFIG.vision_model == old:
                CONFIG.vision_model = arg
                save_settings({"openai_model": arg, "vision_model": arg})
            else:
                save_settings({"openai_model": arg})
            return True, f"[ok] Облачная модель: {arg} (сохранено)"
        CONFIG.model = arg
        save_settings({"model": arg})
        return True, f"[ok] Локальная модель Ollama: {arg} (сохранено)"
    if sub in {"url", "адрес"}:
        if not arg.startswith(("http://", "https://")):
            return True, "[brain] Использование: /brain url https://api.openai.com/v1"
        CONFIG.openai_base_url = arg.rstrip("/")
        save_settings({"openai_base_url": CONFIG.openai_base_url})
        return True, f"[ok] API URL: {CONFIG.openai_base_url}"
    return True, "[brain] Неизвестная подкоманда.\n" + _brain_usage()


def handle_command(user: str, agent: Agent) -> tuple[bool, str | None]:
    """Handle slash commands. Returns (handled, reply_to_print)."""
    low = user.strip().lower()
    if low in {"/q", "/quit", "/exit", "выход", "стоп"}:
        return True, "__EXIT__"
    if low in {"/reset", "/clear"}:
        agent.reset()
        return True, "[ok] Контекст сброшен."
    if low == "/models":
        models, err = list_brain_models()
        if not models:
            return True, f"[models] {err or 'Список моделей пуст.'}"
        cur = active_brain_model()
        lines = [f"[models] Мозг: {brain_status_line()}", "[models] Доступные модели:"]
        limit = 60
        for i, m in enumerate(models[:limit], 1):
            mark = " (текущая)" if m == cur else ""
            lines.append(f"  {i}. {m}{mark}")
        if len(models) > limit:
            lines.append(f"  … и ещё {len(models) - limit}")
        lines.append("Смена: /model <имя или номер>")
        return True, "\n".join(lines)
    if low == "/model":
        return True, f"[model] Текущая модель: {active_brain_model()} ({brain_status_line()})\nСмена: /model <имя или номер>"
    if low.startswith("/model "):
        arg = user.strip()[7:].strip()
        if not arg:
            return True, f"[model] Текущая модель: {active_brain_model()}"
        chosen = arg
        if arg.isdigit():
            models, err = list_brain_models()
            if not models:
                return True, f"[model] Не удалось получить список моделей: {err or 'пусто'}"
            idx = int(arg) - 1
            if 0 <= idx < len(models):
                chosen = models[idx]
            else:
                return True, f"[model] Нет модели с номером {arg}."
        if active_brain_provider() == "openai":
            old = CONFIG.openai_model
            CONFIG.openai_model = chosen
            if CONFIG.vision_model and CONFIG.vision_model == old:
                CONFIG.vision_model = chosen
                save_settings({"openai_model": chosen, "vision_model": chosen})
            else:
                save_settings({"openai_model": chosen})
            return True, f"[ok] Облачная модель переключена на: {chosen} (сохранено)"
        CONFIG.model = chosen
        save_settings({"model": CONFIG.model})
        return True, f"[ok] Локальная модель переключена на: {CONFIG.model} (сохранено)"
    if low == "/memory":
        from freedompilot.memory import get_facts
        facts = get_facts()
        if not facts:
            return True, "[memory] Память пуста."
        return True, "[memory] Сохранённые факты:\n" + "\n".join(f"- {f}" for f in facts)
    if low == "/memory clear":
        from freedompilot.memory import clear_memory
        clear_memory()
        return True, "[memory] Память очищена."
    if low == "/safety":
        return True, f"[safety] Текущий режим: {CONFIG.safety_mode} (доступно: normal, strict)"
    if low.startswith("/safety "):
        mode = low.split(None, 1)[1].strip()
        if mode not in {"normal", "strict"}:
            return True, "[safety] Использование: /safety normal|strict"
        CONFIG.safety_mode = mode
        save_settings({"safety_mode": mode})
        return True, f"[ok] Режим безопасности: {mode} (сохранено)"
    if low == "/mode":
        return True, (f"[mode] Текущий режим: {CONFIG.mode} (доступно: skydive, voice, ptt, text). "
                      "Оверлей FreedomPilot запускается по умолчанию: python main.py --skydive")
    if low.startswith("/mode "):
        mode = low.split(None, 1)[1].strip()
        if mode in {"voice-loop", "voice"}:
            mode = "voice"
        if mode not in {"skydive", "voice", "ptt", "text"}:
            return True, "[mode] Использование: /mode skydive|voice|ptt|text"
        CONFIG.mode = mode
        save_settings({"mode": mode})
        if mode == "skydive":
            return True, "[ok] Режим сохранён: skydive. Запуск: python main.py (или python main.py --skydive)"
        return True, f"[ok] Режим сохранён: {mode}. Запуск: python main.py --legacy (или с флагом --{mode})"
    if low == "/brain" or low.startswith("/brain "):
        return handle_brain_command(user.strip())
    if low == "/vision":
        try:
            res = resolve_vision_model(None, provider=CONFIG.vision_provider)
        except Exception:
            res = None
        head = (f"[vision] provider={CONFIG.vision_provider}, model={CONFIG.vision_model or '(по мозгу)'}; "
                f"облачный API: {CONFIG.openai_base_url}, модель {CONFIG.openai_model}, "
                f"ключ={'установлен' if has_cloud_key() else 'не задан'}")
        if res:
            return True, head + f"\n[vision] Активная модель зрения: {res[0]} ({res[1]})"
        return True, (head + "\n[vision] Vision-модель не найдена.\n"
                      "  Облако: /brain provider openai|openrouter|gemini|gigachat|aistudio, затем /brain key <КЛЮЧ>\n"
                      "  Локально: /brain local, затем ollama pull qwen3-vl:8b\n"
                      "  Или: /vision provider ollama|openai|auto, /vision key <KEY>, /vision url <URL>, /vision <модель>")
    if low.startswith("/vision "):
        rest = user.strip()[7:].strip()
        sub, _, arg = rest.partition(" ")
        sub_l = sub.lower()
        arg = arg.strip()
        if sub_l == "provider":
            prov = arg.lower()
            if prov not in {"ollama", "openai", "auto"}:
                return True, "[vision] Использование: /vision provider ollama|openai|auto"
            CONFIG.vision_provider = normalize_vision_provider(prov, default="openai")
            if CONFIG.vision_provider == "openai" and (not CONFIG.vision_model or is_local_ollama_name(CONFIG.vision_model)):
                CONFIG.vision_model = ""
            elif CONFIG.vision_provider == "ollama" and (not CONFIG.vision_model or is_cloud_vision_name(CONFIG.vision_model)):
                CONFIG.vision_model = "qwen3-vl:8b"
            save_settings({"vision_provider": CONFIG.vision_provider, "vision_model": CONFIG.vision_model})
            return True, f"[ok] Vision-провайдер: {CONFIG.vision_provider}"
        if sub_l == "key":
            if not arg:
                return True, "[vision] Использование: /vision key <API_KEY>"
            apply_cloud_config(api_key=arg, save=True)
            return True, "[ok] Ключ OpenAI-совместимого API сохранён (не отображается). " + brain_status_line()
        if sub_l == "url":
            if not arg.startswith(("http://", "https://")):
                return True, "[vision] Использование: /vision url https://api.openai.com/v1"
            CONFIG.openai_base_url = arg.rstrip("/")
            save_settings({"openai_base_url": CONFIG.openai_base_url})
            return True, f"[ok] openai_base_url: {CONFIG.openai_base_url}"
        if sub_l == "openai-model":
            if not arg:
                return True, "[vision] Использование: /vision openai-model <имя_модели>"
            old = CONFIG.openai_model
            CONFIG.openai_model = arg
            if CONFIG.vision_model and CONFIG.vision_model == old:
                CONFIG.vision_model = arg
                save_settings({"openai_model": arg, "vision_model": arg})
            else:
                save_settings({"openai_model": arg})
            return True, f"[ok] openai_model: {arg}"
        # /vision <model> — switch the active vision model (provider detected from the name)
        CONFIG.vision_model = rest
        CONFIG.vision_provider = detect_provider_for_model(rest, default=CONFIG.vision_provider)
        save_settings({"vision_model": CONFIG.vision_model, "vision_provider": CONFIG.vision_provider})
        return True, f"[ok] Vision-модель: {CONFIG.vision_model} (провайдер: {CONFIG.vision_provider})"
    if low == "/tts":
        key = CONFIG.elevenlabs_api_key
        key_show = ("установлен" if key else "не задан")
        return True, (
            f"[tts] backend={CONFIG.tts_backend}, silero_speaker={CONFIG.silero_speaker}, "
            f"elevenlabs_key={key_show}, voice_id={CONFIG.elevenlabs_voice_id}"
        )
    if low.startswith("/tts "):
        arg = user.strip().split(None, 2)
        sub = arg[1].lower() if len(arg) > 1 else ""
        if sub in {"silero", "aidar", "baya", "kseniya", "xenia", "eugene"}:
            CONFIG.tts_backend = "silero"
            if sub != "silero":
                CONFIG.silero_speaker = sub
            elif len(arg) >= 3:
                CONFIG.silero_speaker = arg[2].strip() or "aidar"
            save_settings({"tts_backend": "silero", "silero_speaker": CONFIG.silero_speaker})
            return True, f"[ok] TTS: silero (voice={CONFIG.silero_speaker})"
        if sub in {"windows", "local", "sapi"}:
            CONFIG.tts_backend = "windows"
            save_settings({"tts_backend": "windows"})
            return True, "[ok] TTS: windows (локально)"
        if sub in {"elevenlabs", "11labs", "eleven"}:
            CONFIG.tts_backend = "elevenlabs"
            save_settings({"tts_backend": "elevenlabs"})
            return True, "[ok] TTS: elevenlabs (нужен API key: /tts key <KEY>)"
        if sub in {"onecore", "pavel", "winrt"}:
            CONFIG.tts_backend = "onecore"
            # default to Pavel if switching to onecore
            if len(arg) >= 3:
                CONFIG.tts_voice_hint = arg[2].strip()
                save_settings({"tts_backend": "onecore", "tts_voice_hint": CONFIG.tts_voice_hint})
                return True, f"[ok] TTS: onecore (voice={CONFIG.tts_voice_hint})"
            save_settings({"tts_backend": "onecore"})
            return True, "[ok] TTS: onecore (Pavel/Irina). Можно: /tts onecore Pavel"
        if sub == "key" and len(arg) >= 3:
            CONFIG.elevenlabs_api_key = arg[2].strip()
            save_settings({"elevenlabs_api_key": CONFIG.elevenlabs_api_key})
            return True, "[ok] ElevenLabs API key сохранён."
        if sub == "voice" and len(arg) >= 3:
            CONFIG.elevenlabs_voice_id = arg[2].strip()
            save_settings({"elevenlabs_voice_id": CONFIG.elevenlabs_voice_id})
            return True, f"[ok] ElevenLabs voice_id сохранён: {CONFIG.elevenlabs_voice_id}"
        return True, (
            "[tts] Использование: /tts silero [aidar|baya|kseniya|xenia|eugene] | "
            "/tts onecore [Pavel|Irina] | /tts windows | /tts elevenlabs | "
            "/tts key <KEY> | /tts voice <VOICE_ID>"
        )
    return False, None


BANNER = r"""
     _                  _
    | | __ _ _ ____   _(_)___
 _  | |/ _` | '__\ \ / / / __|
| |_| | (_| | |   \ V /| \__ \
 \___/ \__,_|_|    \_/ |_|___/   cloud brain

Голосовой ИИ-агент: облачный мозг + управление компьютером
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FreedomPilot - голосовой ИИ-агент с ОБЛАЧНЫМ мозгом (FreedomPilot-оверлей по умолчанию)")
    p.add_argument("--skydive", action="store_true", help="FreedomPilot-оверлей: агент видит экран, кликает и печатает (режим по умолчанию)")
    p.add_argument("--legacy", action="store_true", help="Классический консольный режим из настроек (без оверлея)")
    p.add_argument("--brain-provider", type=str, default=None, choices=["openai", "ollama"],
                   help="Мозг: openai (облако, по умолчанию) или ollama (локально)")
    p.add_argument("--cloud-provider", type=str, default=None, choices=list(CLOUD_PRESETS.keys()),
                   help="Облачный провайдер: openai, openrouter, gemini, groq, gigachat, aistudio, custom")
    p.add_argument("--setup-brain", action="store_true", help="Мастер настройки облачного мозга (провайдер + API-ключ) и выход")
    p.add_argument("--brain-status", action="store_true", help="Показать состояние мозга (без секретов) и выйти")
    p.add_argument("--vision-model", type=str, default=None, help="Vision-модель для FreedomPilot (gpt-4.1-mini, google/gemini-2.5-flash, qwen3-vl:8b и т.п.)")
    p.add_argument("--vision-provider", type=str, default=None, choices=["ollama", "openai", "auto"], help="Провайдер зрения: openai (облако), ollama (локально) или auto")
    p.add_argument("--text", action="store_true", help="Legacy: текстовый режим (без микрофона)")
    p.add_argument("--voice-loop", action="store_true", help="Legacy: постоянное прослушивание с wake-word")
    p.add_argument("--ptt", action="store_true", help="Legacy: push-to-talk (Enter чтобы говорить)")
    p.add_argument("--no-tts", action="store_true", help="Отключить озвучку ответов")
    p.add_argument("--no-wizard", action="store_true", help="Не запускать мастер настройки облачного мозга")
    p.add_argument("--model", type=str, default=None, help="Модель мозга: для облака — имя облачной модели, для Ollama — локальной")
    p.add_argument("--lang", type=str, default=None, help="Язык распознавания: ru, en, auto")
    p.add_argument("--mic", type=int, default=None, help="Индекс микрофона (см. --list-mics)")
    p.add_argument("--list-mics", action="store_true", help="Показать список микрофонов и выйти")
    p.add_argument("--mic-test", action="store_true", help="Проверить микрофон (показать уровень звука)")
    return p.parse_args()


def apply_model_override(args: argparse.Namespace) -> None:
    if not args.model:
        return
    m = args.model.strip()
    if active_brain_provider() == "openai":
        old = CONFIG.openai_model
        CONFIG.openai_model = m
        if CONFIG.vision_model and CONFIG.vision_model == old:
            CONFIG.vision_model = m
    else:
        CONFIG.model = m


def apply_vision_overrides(args: argparse.Namespace) -> tuple[str | None, str | None]:
    """Apply CLI vision flags to CONFIG. Returns explicit (model, provider) overrides for the UI."""
    ui_model: str | None = None
    ui_provider: str | None = None

    if args.vision_model:
        m = args.vision_model.strip()
        if args.vision_provider:
            prov = normalize_vision_provider(args.vision_provider, default="openai")
            if prov == "openai" and is_local_ollama_name(m):
                m = ""
            elif prov == "ollama" and is_cloud_vision_name(m):
                m = ""
        else:
            prov = detect_provider_for_model(m, default=CONFIG.vision_provider or "openai")
        CONFIG.vision_provider = prov
        if m:
            CONFIG.vision_model = m
            ui_model = m
        elif prov == "openai":
            CONFIG.vision_model = ""
        elif prov == "ollama":
            CONFIG.vision_model = "qwen3-vl:8b"
        else:
            CONFIG.vision_model = ""
        ui_provider = prov
    elif args.vision_provider:
        prov = normalize_vision_provider(args.vision_provider, default="openai")
        CONFIG.vision_provider = prov
        if prov == "openai" and (not CONFIG.vision_model or is_local_ollama_name(CONFIG.vision_model)):
            CONFIG.vision_model = ""
        elif prov == "ollama":
            if not CONFIG.vision_model or is_cloud_vision_name(CONFIG.vision_model):
                CONFIG.vision_model = "qwen3-vl:8b"
            elif not is_cloud_vision_name(CONFIG.vision_model):
                pass
        ui_provider = prov
    else:
        # Normalize a stale saved pair (cloud provider + local model, or vice versa).
        if CONFIG.vision_provider == "openai" and (not CONFIG.vision_model or is_local_ollama_name(CONFIG.vision_model)):
            CONFIG.vision_model = ""
        elif CONFIG.vision_provider == "ollama":
            if not CONFIG.vision_model:
                CONFIG.vision_model = "qwen3-vl:8b"
            elif is_cloud_vision_name(CONFIG.vision_model):
                CONFIG.vision_model = "qwen3-vl:8b"

    return ui_model, ui_provider


def run_skydive_mode(args: argparse.Namespace) -> int:
    """Launch the FreedomPilot overlay GUI (default mode)."""
    ui_model, ui_provider = apply_vision_overrides(args)

    need_key = (CONFIG.vision_provider == "openai") and not has_cloud_key()
    if need_key and not args.no_wizard and _can_prompt():
        run_brain_wizard(force=False)
        # Preserve per-run CLI overrides after the wizard saved its own settings.
        if args.cloud_provider:
            apply_cloud_config(provider=args.cloud_provider, reset_vision=True, save=False)
        apply_model_override(args)
        if args.vision_model or args.vision_provider:
            ui_model, ui_provider = apply_vision_overrides(args)

    print(BANNER)
    print("Режим: FreedomPilot — оверлей поверх экрана (агент видит экран и управляет ПК).")
    if CONFIG.vision_provider == "openai":
        print(f"Мозг/зрение: {effective_cloud_vision_model()} · облако ({cloud_preset()['title']})")
        print(f"API: {CONFIG.openai_base_url} · ключ: {'задан' if has_cloud_key() else 'НЕ ЗАДАН'}")
        if not has_cloud_key():
            print("[FreedomPilot] " + cloud_setup_hint())
            print("[FreedomPilot] Можно ввести прямо в оверлее: /brain key <КЛЮЧ> (или /brain provider ...).")
    elif CONFIG.vision_provider == "auto":
        res = None
        try:
            res = resolve_vision_model(CONFIG.vision_model or None, provider="auto")
        except Exception:
            res = None
        if res:
            where = f"облако ({cloud_preset()['title']})" if res[1] == "openai" else f"локально (Ollama {CONFIG.ollama_url})"
            print(f"Мозг/зрение: {res[0]} · {where}")
        else:
            print("Мозг/зрение: не найдена vision-модель (нужен ключ облака или ollama pull qwen3-vl:8b)")
    else:
        vm = CONFIG.vision_model or "qwen3-vl:8b"
        print(f"Мозг/зрение: {vm} · локально (Ollama {CONFIG.ollama_url})")
        print(f"[FreedomPilot] Если модели нет: ollama pull {vm}")
    print()

    try:
        from freedompilot.skydive_ui import run_skydive
    except Exception as e:
        print(f"[FreedomPilot] Не удалось запустить GUI-оверлей: {e}")
        print("[FreedomPilot] Нужен tkinter (входит в стандартный Python для Windows).")
        return 1

    try:
        return run_skydive(model=ui_model, provider=ui_provider)
    except KeyboardInterrupt:
        print("\n[FreedomPilot] Выход.")
        return 0


def main() -> int:
    args = parse_args()
    apply_saved_settings()

    # Per-run brain overrides (not saved; use /brain or --setup-brain to persist).
    if args.brain_provider:
        if args.brain_provider == "ollama":
            apply_local_brain(save=False)
        else:
            CONFIG.llm_provider = "openai"
            CONFIG.vision_provider = "openai"
            if not CONFIG.vision_model or is_local_ollama_name(CONFIG.vision_model):
                CONFIG.vision_model = ""
    if args.cloud_provider:
        apply_cloud_config(provider=args.cloud_provider, reset_vision=True, save=False)
    apply_model_override(args)
    if args.lang:
        CONFIG.language = args.lang
    if args.no_tts:
        CONFIG.tts_enabled = False
    if args.mic is not None:
        CONFIG.mic_device = args.mic
        save_settings({"mic_device": args.mic})

    if args.brain_status:
        ok, msg = check_brain()
        print(f"[Мозг] {brain_status_line()}")
        print(f"[Мозг] {msg}")
        return 0
    if args.setup_brain:
        run_brain_wizard(force=True)
        return 0

    if args.list_mics:
        return list_mics()
    if args.mic_test:
        return mic_test()

    # FreedomPilot GUI is the default; legacy console modes only via explicit flags or --legacy.
    if args.skydive:
        mode = "skydive"
    elif args.text:
        mode = "text"
    elif args.voice_loop:
        mode = "voice"
    elif args.ptt:
        mode = "ptt"
    elif args.legacy:
        mode = CONFIG.mode if CONFIG.mode in {"text", "voice", "ptt"} else "ptt"
    else:
        mode = "skydive"

    if mode == "skydive":
        return run_skydive_mode(args)

    need_key = (active_brain_provider() == "openai") and not has_cloud_key()
    if need_key and not args.no_wizard and _can_prompt():
        run_brain_wizard(force=False)
        if args.cloud_provider:
            apply_cloud_config(provider=args.cloud_provider, reset_vision=True, save=False)
        apply_model_override(args)

    print(BANNER)
    if active_brain_provider() == "openai":
        print(f"Мозг:   облако · {cloud_preset()['title']} · {active_brain_model()}")
        print(f"API:    {CONFIG.openai_base_url} · ключ: {'задан' if has_cloud_key() else 'НЕ ЗАДАН'}")
    else:
        print(f"Мозг:   локально · Ollama · {CONFIG.model}")
        print(f"Ollama: {CONFIG.ollama_url}")
    print(f"Язык:   {CONFIG.language}")
    print()

    ok, msg = check_brain()
    print(f"[Мозг] {msg}")
    if not ok and active_brain_provider() == "ollama":
        # try to auto-pick an available Ollama model
        try:
            import requests
            resp = requests.get(CONFIG.ollama_url.rstrip("/") + "/api/tags", timeout=5)
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            if models and ("не найдена" in msg.lower() or "not found" in msg.lower()):
                CONFIG.model = models[0]
                save_settings({"model": CONFIG.model})
                print(f"[Ollama] Автоматически выбрана доступная модель: {CONFIG.model} (сохранено)")
                ok = True
        except Exception:
            pass
    if not ok:
        print()
        print("Подсказка:")
        if active_brain_provider() == "openai":
            print("  1) Запустите: run.bat --setup-brain  (мастер выбора облачного провайдера и ключа)")
            print("  2) Или введите в чате: /brain key <API-КЛЮЧ>")
            print("  3) Или задайте OPENAI_API_KEY и FREEDOMPILOT_OPENAI_MODEL (для OpenRouter — OPENROUTER_API_KEY)")
            print("  Локальный режим (Ollama): run.bat --brain-provider ollama")
            print()
            print("Можно продолжить — но запросы к модели будут ошибкой, пока ключ не задан.")
        else:
            print("  1) Установи Ollama: https://ollama.com/download")
            print("  2) Запусти Ollama (она обычно работает в фоне)")
            print("  3) Скачай модель:   ollama pull qwen3-vl:8b")
            print()
            print("Можно продолжить — но запросы к модели будут ошибкой, пока Ollama не готова.")
    print()

    tts = TTS()
    tts.start()
    if tts.enabled:
        print("[TTS] Озвучка включена.")
        tts.speak("FreedomPilot готов к работе.")
    else:
        print("[TTS] Озвучка выключена.")

    agent = Agent()

    def on_tool(name: str, tool_args: dict) -> None:
        # short console log
        pretty = ", ".join(f"{k}={repr(v)[:60]}" for k, v in (tool_args or {}).items())
        print(f"  [tool] {name}({pretty})")

    if mode == "text":
        return run_text_mode(agent, tts, on_tool)

    # try to init STT
    stt = None
    try:
        from freedompilot.stt import STT

        stt = STT()
        # lazy load on first listen; but preflight audio deps
        import sounddevice  # noqa: F401
        # optional backends: faster-whisper or vosk
        try:
            import faster_whisper  # noqa: F401
        except Exception:
            import vosk  # noqa: F401
    except Exception as e:
        print(f"[STT] Голосовой ввод недоступен: {e}")
        print("[STT] Перехожу в текстовый режим. Установи зависимости: pip install -r requirements.txt")
        return run_text_mode(agent, tts, on_tool)

    if mode == "voice":
        return run_voice_loop(agent, stt, tts, on_tool)
    # default: push-to-talk (reliable)
    return run_push_to_talk(agent, stt, tts, on_tool)


def run_text_mode(agent: Agent, tts: TTS, on_tool) -> int:
    print("Режим: ТЕКСТ. Введите запрос и нажмите Enter.")
    print("Команды: /brain настройка мозга, /models список моделей, /model <имя|номер>, /reset сброс, /q выход")
    print()
    while True:
        try:
            user = input("Вы> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nПока!")
            return 0
        if not user:
            continue
        handled, result = handle_command(user, agent)
        if handled:
            if result == "__EXIT__":
                print("Пока!")
                return 0
            print(result)
            continue

        reply = agent.ask(user, on_tool=on_tool)
        print(f"\n{CONFIG.name}> {reply}\n")
        tts.speak(reply)
    return 0


def run_push_to_talk(agent: Agent, stt, tts: TTS, on_tool) -> int:
    print("Режим: ГОЛОС + ТЕКСТ.")
    print("  - Нажми Enter, чтобы начать говорить (запись до паузы)")
    print("  - Или набери текст и нажми Enter")
    print("  - /brain настройка мозга, /models модели, /model <имя|номер>, /reset сброс, /q выход")
    print()
    while True:
        try:
            user = input("Вы (Enter=говорить)> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nПока!")
            return 0

        if user:
            handled, result = handle_command(user, agent)
            if handled:
                if result == "__EXIT__":
                    print("Пока!")
                    return 0
                print(result)
                continue

        if not user:
            # voice capture
            try:
                user = stt.listen_once()
            except KeyboardInterrupt:
                print("\n[отменено]")
                continue
            except Exception as e:
                print(f"[STT] Ошибка записи/распознавания: {e}")
                continue
            if not user:
                print("[STT] Ничего не распознано. Попробуй ещё раз.")
                continue
            print(f"Вы (голос)> {user}")

        # quick local exit commands by voice
        if user.lower().strip(" .,!") in {"выход", "стоп", "хватит", "exit", "quit", "stop"}:
            reply = "Отключаюсь. До связи!"
            print(f"\n{CONFIG.name}> {reply}\n")
            tts.speak(reply)
            return 0

        reply = agent.ask(user, on_tool=on_tool)
        print(f"\n{CONFIG.name}> {reply}\n")
        tts.speak(reply)
    return 0


def _wake_variants() -> list[str]:
    wake = (CONFIG.wake_word or "").lower().strip()
    variants = []
    if wake:
        variants.append(wake)
    # common recognition variants
    for v in ["фридомпилот", "гига пилот", "гигапила", "гигапило", "freedompilot"]:
        if v not in variants:
            variants.append(v)
    return variants


def _has_wake_word(text: str) -> bool:
    low = text.lower().strip()
    return any(v in low for v in _wake_variants())


def list_mics() -> int:
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        print("Доступные аудиоустройства (вход = микрофон):\n")
        for i, d in enumerate(devices):
            ins = int(d.get("max_input_channels", 0) or 0)
            outs = int(d.get("max_output_channels", 0) or 0)
            if ins > 0:
                mark = "*" if CONFIG.mic_device == i else " "
                print(f"{mark} [{i}] {d.get('name')}  (in={ins}, out={outs}, default_sr={int(d.get('default_samplerate',0))})")
        print("\nИспользование: python main.py --mic 11")
        return 0
    except Exception as e:
        print(f"Ошибка: {e}")
        return 1


def mic_test() -> int:
    try:
        import sounddevice as sd
        import numpy as np
        from freedompilot.stt import _pick_input_device

        dev = CONFIG.mic_device if CONFIG.mic_device is not None else _pick_input_device()
        d = sd.query_devices(dev)
        sr = int(d.get("default_samplerate", 44100) or 44100)
        print(f"Тест микрофона: [{dev}] {d.get('name')} @ {sr}Hz")
        print("Говорите в микрофон 5 секунд... (Ctrl+C чтобы остановить)\n")
        block = int(sr * 0.1)

        def cb(indata, frames, time_info, status):
            rms = float(np.sqrt(np.mean(indata ** 2)))
            bars = int(min(50, rms * 500))
            print("\r" + ("#" * bars).ljust(50) + f" rms={rms:.4f}", end="", flush=True)

        with sd.InputStream(device=dev, channels=1, samplerate=sr, dtype="float32", blocksize=block, callback=cb):
            sd.sleep(5000)
        print("\nГотово.")
        return 0
    except KeyboardInterrupt:
        print("\nОстановлено.")
        return 0
    except Exception as e:
        print(f"Ошибка микрофона: {e}")
        return 1


def _strip_wake_word(text: str) -> str:
    cleaned = text.strip()
    low_clean = cleaned.lower()
    for wake in _wake_variants():
        for p in [wake, "эй " + wake, "hey " + wake, "ok " + wake, "алло " + wake]:
            if low_clean == p:
                return ""
            if low_clean.startswith(p + " "):
                return cleaned[len(p):].strip(" ,.!:") or ""
            if low_clean.startswith(p + ","):
                return cleaned[len(p) + 1:].strip(" ,.!:") or ""
    # if wake word appears elsewhere, remove just the wake word token
    for wake in _wake_variants():
        if wake in low_clean:
            idx = low_clean.find(wake)
            cleaned2 = (cleaned[:idx] + " " + cleaned[idx + len(wake):]).strip(" ,.!:")
            return cleaned2
    return cleaned


def run_voice_loop(agent: Agent, stt, tts: TTS, on_tool) -> int:
    print("Режим: ГОЛОСОВОЙ (hands-free).")
    print(f"  - Скажите '{CONFIG.wake_word}' и команду (например: \"FreedomPilot, открой блокнот\")")
    print("  - После ответа можно сразу говорить снова.")
    print("  - Скажите 'FreedomPilot стоп' или нажмите Ctrl+C для выхода.")
    print()
    active = False  # after wake word or after reply, accept next command more loosely
    mic_errors = 0
    while True:
        try:
            user = stt.listen_once(max_seconds=25, silence_seconds=1.4)
            mic_errors = 0
        except KeyboardInterrupt:
            print("\nПока!")
            return 0
        except Exception as e:
            msg = str(e)
            print(f"[STT] Ошибка: {msg}")
            if "микрофон" in msg.lower() or "device" in msg.lower() or "input" in msg.lower():
                mic_errors += 1
                if mic_errors >= 2:
                    print("[STT] Переключаюсь в текстовый режим.")
                    return run_text_mode(agent, tts, on_tool)
            continue

        if not user:
            continue

        print(f"Вы (голос)> {user}")
        low = user.lower().strip(" .,!:")

        if low in {"выход", "стоп", "хватит", "exit", "quit", "stop", "фридомпилот стоп", "фридомпилот выход"}:
            reply = "Отключаюсь. До связи!"
            print(f"\n{CONFIG.name}> {reply}\n")
            tts.speak(reply, wait=True)
            return 0

        has_wake = _has_wake_word(user)

        # If not active and no wake word, ignore (background chatter)
        if not active and not has_wake:
            continue

        command = _strip_wake_word(user) if has_wake else user.strip()
        if not command:
            # user just said "FreedomPilot"
            tts.speak("Да, слушаю.", wait=True)
            active = True
            continue

        # reset active after consuming
        active = False

        reply = agent.ask(command, on_tool=on_tool)
        print(f"\n{CONFIG.name}> {reply}\n")
        tts.speak(reply, wait=True)
        # small pause to avoid mic picking up tail of speaker audio
        import time as _time
        _time.sleep(0.3)
        # stay active for follow-up without requiring wake word once
        active = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

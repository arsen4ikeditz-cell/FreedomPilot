from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Cloud "brain" presets (OpenAI-compatible /chat/completions providers)
# ---------------------------------------------------------------------------
CLOUD_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "title": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "env_key": "OPENAI_API_KEY",
        "key_url": "https://platform.openai.com/api-keys",
        "note": "модель понимает изображения и хорошо следует инструкциям",
    },
    "openrouter": {
        "title": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
        "env_key": "OPENROUTER_API_KEY",
        "key_url": "https://openrouter.ai/keys",
        "note": "один ключ — много моделей (OpenAI, Google, Anthropic и др.)",
    },
    "gemini": {
        "title": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
        "key_url": "https://aistudio.google.com/apikey",
        "note": "есть бесплатный лимит в Google AI Studio",
    },
    "groq": {
        "title": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "env_key": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
        "note": "очень быстрый; модель Llama 4 Scout поддерживает изображения",
    },
    "gigachat": {
        "title": "GigaChat",
        "base_url": "https://api.giga.chat/v1",
        "model": "GigaChat-3-Pro",
        "env_key": "GIGACHAT_API_KEY",
        "key_url": "https://developers.sber.ru/studio",
        "note": "российский провайдер Сбера; ключ — «Ключ авторизации» (Authorization Key) из Studio: base64 от Client ID:Client Secret",
    },
    "aistudio": {
        "title": "GigaChat Omni (AI Studio)",
        "base_url": "https://api.aistudio.giga.chat/v1",
        "model": "GigaChat-3.5-Omni-435B-A28B",
        "env_key": "AISTUDIO_API_KEY",
        "key_url": "https://aistudio.giga.chat/api-keys",
        "note": "GigaPlatform AI Studio: ключ со страницы «API-ключ» (aistudio.giga.chat/api-keys); модели GigaChat-3.5-Omni-435B-A28B, GigaChat-4-708B-A41B, GigaChat-4-37B-A4B",
    },
    "custom": {
        "title": "Свой OpenAI-совместимый сервер",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "env_key": "OPENAI_API_KEY",
        "key_url": "",
        "note": "любой /v1/chat/completions (Together, Fireworks, DeepSeek, локальный прокси и т.п.)",
    },
    "ovhcloud": {
        "title": "OVHcloud AI Endpoints (бесплатно, без ключа)",
        "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        "model": "qwen3-vl-30b-a3b",
        "env_key": "OVHCLOUD_API_KEY",
        "key_url": "",
        "note": "анонимный бесплатный доступ без ключа: до 2 запросов/мин на IP и модель; vision-модели qwen3-vl-30b-a3b, gemma-4-26b-a4b, Qwen2.5-VL-72B-Instruct",
        "keyless": "1",
    },
}

# GigaChat OAuth2 (client_credentials): Authorization Key -> Access token (~30 минут).
GIGACHAT_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
GIGACHAT_SCOPE = "GIGACHAT_API_PERS"

_LOCAL_PROVIDER_ALIASES = {"ollama", "local", "0"}
_CLOUD_VISION_ALIASES = {
    "openai", "cloud", "openai-compatible", "openai_compatible",
    "openrouter", "gemini", "groq", "anthropic", "gigachat", "giga", "sber",
    "aistudio", "ai-studio", "omni", "ovhcloud", "ovh", "ovh-ai",
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def normalize_llm_provider(value: str | None) -> str:
    """Return 'openai' (cloud, default) or 'ollama' (local fallback)."""
    v = (value or "").strip().lower()
    return "ollama" if v in _LOCAL_PROVIDER_ALIASES else "openai"


def normalize_cloud_provider(value: str | None) -> str:
    v = (value or "").strip().lower()
    aliases = {
        "openai": "openai",
        "openrouter": "openrouter",
        "gemini": "gemini",
        "google": "gemini",
        "groq": "groq",
        "gigachat": "gigachat",
        "giga": "gigachat",
        "gigachat-api": "gigachat",
        "sber": "gigachat",
        "сбер": "gigachat",
        "aistudio": "aistudio",
        "ai-studio": "aistudio",
        "ai studio": "aistudio",
        "gigachat-omni": "aistudio",
        "giga-omni": "aistudio",
        "omni": "aistudio",
        "custom": "custom",
        "openai-compatible": "custom",
        "openai_compatible": "custom",
        "compatible": "custom",
        "ovhcloud": "ovhcloud",
        "ovh": "ovhcloud",
        "ovh-ai": "ovhcloud",
        "ovhcloud-ai": "ovhcloud",
        "ovh ai": "ovhcloud",
    }
    return aliases.get(v, "openai")


def normalize_vision_provider(value: str | None, default: str = "openai") -> str:
    v = (value or "").strip().lower()
    if v in {"ollama", "local"}:
        return "ollama"
    if v == "auto":
        return "auto"
    if v in _CLOUD_VISION_ALIASES:
        return "openai"
    return default if default in {"openai", "ollama", "auto"} else "openai"


def cloud_env_key(provider: str | None = None) -> str:
    """API key from environment for the selected cloud provider (env wins over saved settings)."""
    name = normalize_cloud_provider(provider if provider is not None else CONFIG.cloud_provider)
    preset = CLOUD_PRESETS[name]
    for var in (preset.get("env_key", ""), "FREEDOMPILOT_API_KEY"):
        if not var:
            continue
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    return ""


def _saved_cloud_key(data: dict, provider: str) -> str:
    """Stored key for a cloud provider: per-provider map first, then the legacy single key."""
    keys_map = data.get("cloud_api_keys")
    if isinstance(keys_map, dict):
        val = str(keys_map.get(provider) or "").strip()
        if val:
            return val
    return str(data.get("openai_api_key") or "").strip()


def cloud_preset(provider: str | None = None) -> dict[str, str]:
    return CLOUD_PRESETS[normalize_cloud_provider(provider if provider is not None else CONFIG.cloud_provider)]


def cloud_is_keyless(provider: str | None = None) -> bool:
    """True for providers that accept requests without an API key."""
    name = normalize_cloud_provider(provider if provider is not None else CONFIG.cloud_provider)
    return str(CLOUD_PRESETS.get(name, {}).get("keyless", "")).strip() == "1"


def _settings_path() -> Path:
    # store next to project (working dir) for simplicity
    return Path.cwd() / "freedompilot_settings.json"


def load_settings() -> dict:
    p = _settings_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(patch: dict) -> None:
    p = _settings_path()
    data = load_settings()
    data.update(patch)
    try:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


@dataclass
class Config:
    # ---- Brain: cloud LLM by default (OpenAI-compatible API) ----
    # llm_provider: "openai" = cloud (OpenAI / OpenRouter / Gemini / Groq / custom),
    #               "ollama" = local fallback.
    llm_provider: str = field(default_factory=lambda: _env("FREEDOMPILOT_LLM_PROVIDER", "openai"))
    cloud_provider: str = field(default_factory=lambda: _env("FREEDOMPILOT_CLOUD_PROVIDER", "openai"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", ""))
    openai_api_key: str = field(default_factory=lambda: "")  # resolved in __post_init__ (provider-aware env / saved)
    openai_model: str = field(default_factory=lambda: _env("FREEDOMPILOT_OPENAI_MODEL", ""))
    llm_timeout: int = field(default_factory=lambda: int(_env("FREEDOMPILOT_LLM_TIMEOUT", "120") or "120"))
    # ---- GigaChat (OAuth2: Authorization Key -> Access token; токен живёт ~30 минут) ----
    gigachat_oauth_url: str = field(default_factory=lambda: _env("GIGACHAT_OAUTH_URL", GIGACHAT_OAUTH_URL))
    gigachat_scope: str = field(default_factory=lambda: _env("GIGACHAT_SCOPE", GIGACHAT_SCOPE))
    # У Сбера цепочка сертификатов не проходит стандартную проверку Python — по умолчанию не проверяем.
    gigachat_verify_ssl: bool = field(default_factory=lambda: _env("GIGACHAT_VERIFY_SSL", "0") == "1")

    # ---- Local fallback (Ollama) ----
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    model: str = field(default_factory=lambda: _env("FREEDOMPILOT_MODEL", "hf.co/ai-sage/GigaChat4-37B-A4B-GGUF:Q4_K_M"))
    temperature: float = 0.3
    max_steps: int = 12  # max tool-use steps per request

    # Speech-to-text (faster-whisper)
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small"))
    whisper_device: str = field(default_factory=lambda: _env("WHISPER_DEVICE", "cpu"))  # "cpu" or "cuda"
    whisper_compute_type: str = field(default_factory=lambda: _env("WHISPER_COMPUTE", "int8"))
    language: str = field(default_factory=lambda: _env("FREEDOMPILOT_LANG", "ru"))  # "ru", "en", or "auto"
    sample_rate: int = 16000
    mic_device: int | None = None

    # Text-to-speech
    tts_enabled: bool = field(default_factory=lambda: _env("FREEDOMPILOT_TTS", "1") != "0")
    tts_backend: str = field(default_factory=lambda: _env("FREEDOMPILOT_TTS_BACKEND", "silero"))  # silero|windows|onecore|edge|elevenlabs
    tts_rate: int = 185  # words per minute (pyttsx3/sapi)
    tts_voice_hint: str = field(default_factory=lambda: _env("FREEDOMPILOT_TTS_VOICE", ""))  # substring to pick voice
    # Голос Silero TTS (v5_ru): aidar — тот же голос, что в промо-ролике FreedomPilot.
    silero_speaker: str = field(default_factory=lambda: _env("FREEDOMPILOT_SILERO_SPEAKER", "aidar"))
    elevenlabs_api_key: str = field(default_factory=lambda: _env("ELEVENLABS_API_KEY", ""))
    elevenlabs_voice_id: str = field(default_factory=lambda: _env("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL"))  # default voice
    elevenlabs_model: str = field(default_factory=lambda: _env("ELEVENLABS_MODEL", "eleven_multilingual_v2"))

    # Behavior
    name: str = "FreedomPilot"
    confirm_dangerous: bool = True
    wake_word: str = field(default_factory=lambda: _env("FREEDOMPILOT_WAKE_WORD", "фридомпилот"))
    voice_mode: bool = True  # False = text-only mode
    # «Только голосовой ввод»: поле ввода отключено, управление голосом (Ctrl+Space / кнопка 🎤).
    voice_only: bool = field(default_factory=lambda: _env("FREEDOMPILOT_VOICE_ONLY", "0") == "1")
    mode: str = field(default_factory=lambda: _env("FREEDOMPILOT_MODE", "skydive"))  # skydive|voice|ptt|text

    # FreedomPilot-style computer use (vision + mouse/keyboard)
    # Vision is cloud too by default: provider "openai" uses the cloud brain's model.
    vision_provider: str = field(default_factory=lambda: _env("FREEDOMPILOT_VISION_PROVIDER", "openai"))  # openai|ollama|auto
    vision_model: str = field(default_factory=lambda: _env("FREEDOMPILOT_VISION_MODEL", ""))  # "" = follow cloud brain
    vision_max_width: int = 1280
    vision_max_height: int = 720
    vision_timeout: int = 240
    vision_think: bool = field(default_factory=lambda: _env("FREEDOMPILOT_VISION_THINK", "0") == "1")
    # Сначала «размышление как в чате» (ответ + план), потом выполнение действий.
    plan_enabled: bool = field(default_factory=lambda: _env("FREEDOMPILOT_PLAN", "1") != "0")
    # Точное прицеливание: координаты клика уточняются по увеличенному фрагменту экрана.
    precision_zoom: bool = field(default_factory=lambda: _env("FREEDOMPILOT_PRECISION_ZOOM", "1") != "0")
    precision_zoom_half: int = field(default_factory=lambda: int(_env("FREEDOMPILOT_PRECISION_ZOOM_HALF", "170")))
    # Быстрая модель для «прицела» (уточнение точки по фрагменту); пусто — основная модель.
    precision_zoom_model: str = field(default_factory=lambda: _env("FREEDOMPILOT_PRECISION_ZOOM_MODEL", ""))
    max_vision_steps: int = field(default_factory=lambda: int(_env("FREEDOMPILOT_MAX_VISION_STEPS", "30")))
    action_settle: float = field(default_factory=lambda: float(_env("FREEDOMPILOT_ACTION_SETTLE", "0.3")))
    # Пауза перед выполнением действия (чтобы интерфейс успел показать шаг).
    action_pre_wait: float = field(default_factory=lambda: float(_env("FREEDOMPILOT_ACTION_PRE_WAIT", "0.05")))
    cursor_duration: float = field(default_factory=lambda: float(_env("FREEDOMPILOT_CURSOR_DURATION", "0.22")))
    # Real-time screen observation (continuous background capture)
    live_screen: bool = field(default_factory=lambda: _env("FREEDOMPILOT_LIVE_SCREEN", "1") != "0")
    live_screen_fps: float = field(default_factory=lambda: float(_env("FREEDOMPILOT_LIVE_FPS", "5")))
    live_change_threshold: float = field(default_factory=lambda: float(_env("FREEDOMPILOT_LIVE_CHANGE", "3.0")))
    live_stale_diff: float = field(default_factory=lambda: float(_env("FREEDOMPILOT_LIVE_STALE_DIFF", "6.0")))

    # Safety
    safety_mode: str = field(default_factory=lambda: _env("FREEDOMPILOT_SAFETY", "normal"))  # strict|normal
    # Commands that require confirmation before running
    dangerous_patterns: tuple[str, ...] = (
        "rm ", "del ", "rmdir", "rd ", "format", "shutdown", "reboot",
        "reg ", "regedit", "Remove-Item", "Stop-Computer", "Restart-Computer",
        "taskkill", "Stop-Process", "mkfs", "dd ", "> /dev", "curl |", "wget |",
        "Invoke-WebRequest", "iwr ", "irm ", "iex", "Invoke-Expression",
        "schtasks", "sc ", "net user", "net localgroup", "bcdedit",
        "diskpart", "cipher /w", "powershell -enc", "-encodedcommand",
        "Set-ExecutionPolicy", "takeown", "icacls", "attrib ", "copy ", "move ",
    )

    def __post_init__(self) -> None:
        self.llm_provider = normalize_llm_provider(self.llm_provider)
        self.cloud_provider = normalize_cloud_provider(self.cloud_provider)
        preset = CLOUD_PRESETS[self.cloud_provider]

        if not (self.openai_base_url or "").strip():
            self.openai_base_url = preset["base_url"]
        self.openai_base_url = self.openai_base_url.strip().rstrip("/")

        # Custom OPENAI_BASE_URL without an explicit provider: label it "custom".
        if (not os.environ.get("FREEDOMPILOT_CLOUD_PROVIDER")
                and self.cloud_provider == "openai"
                and self.openai_base_url != CLOUD_PRESETS["openai"]["base_url"]):
            self.cloud_provider = "custom"
            preset = CLOUD_PRESETS["custom"]

        if not (self.openai_model or "").strip():
            self.openai_model = preset["model"]
        self.openai_model = self.openai_model.strip()

        env_key = cloud_env_key(self.cloud_provider)
        self.openai_api_key = env_key or (self.openai_api_key or "").strip()

        if not os.environ.get("FREEDOMPILOT_VISION_PROVIDER") and self.llm_provider == "ollama":
            self.vision_provider = "ollama"
        self.vision_provider = normalize_vision_provider(self.vision_provider, default="openai")
        self.vision_model = (self.vision_model or "").strip()


CONFIG = Config()


def apply_saved_settings() -> None:
    data = load_settings()
    # ---- local Ollama / legacy settings ----
    if "model" in data and not os.environ.get("FREEDOMPILOT_MODEL"):
        CONFIG.model = str(data["model"])
    if "language" in data and not os.environ.get("FREEDOMPILOT_LANG"):
        CONFIG.language = str(data["language"])
    if "tts_enabled" in data and not os.environ.get("FREEDOMPILOT_TTS"):
        CONFIG.tts_enabled = bool(data["tts_enabled"])
    if "voice_only" in data and not os.environ.get("FREEDOMPILOT_VOICE_ONLY"):
        CONFIG.voice_only = bool(data["voice_only"])
    if "mic_device" in data and not os.environ.get("FREEDOMPILOT_MIC_DEVICE"):
        try:
            CONFIG.mic_device = int(data["mic_device"])
        except Exception:
            CONFIG.mic_device = None
    if "safety_mode" in data and not os.environ.get("FREEDOMPILOT_SAFETY"):
        v = str(data["safety_mode"]).lower().strip()
        if v in {"strict", "normal"}:
            CONFIG.safety_mode = v
    if "mode" in data and not os.environ.get("FREEDOMPILOT_MODE"):
        v = str(data["mode"]).lower().strip()
        if v in {"ptt", "voice", "voice-loop", "text", "skydive"}:
            CONFIG.mode = "voice" if v == "voice-loop" else v
    if "tts_backend" in data and not os.environ.get("FREEDOMPILOT_TTS_BACKEND"):
        CONFIG.tts_backend = str(data["tts_backend"]).lower().strip() or CONFIG.tts_backend
    if "elevenlabs_api_key" in data and not os.environ.get("ELEVENLABS_API_KEY"):
        CONFIG.elevenlabs_api_key = str(data["elevenlabs_api_key"])
    if "elevenlabs_voice_id" in data and not os.environ.get("ELEVENLABS_VOICE_ID"):
        CONFIG.elevenlabs_voice_id = str(data["elevenlabs_voice_id"])
    if "tts_voice_hint" in data and not os.environ.get("FREEDOMPILOT_TTS_VOICE"):
        CONFIG.tts_voice_hint = str(data["tts_voice_hint"])
    if "silero_speaker" in data and not os.environ.get("FREEDOMPILOT_SILERO_SPEAKER"):
        CONFIG.silero_speaker = str(data["silero_speaker"] or "aidar").strip() or "aidar"

    # ---- cloud brain settings ----
    if "llm_provider" in data and not os.environ.get("FREEDOMPILOT_LLM_PROVIDER"):
        CONFIG.llm_provider = normalize_llm_provider(str(data["llm_provider"]))
    # A saved local-only brain without explicit vision settings → local vision too.
    if ("vision_provider" not in data and CONFIG.llm_provider == "ollama"
            and not os.environ.get("FREEDOMPILOT_VISION_PROVIDER")):
        CONFIG.vision_provider = "ollama"

    if "cloud_provider" in data and not os.environ.get("FREEDOMPILOT_CLOUD_PROVIDER"):
        new_provider = normalize_cloud_provider(str(data["cloud_provider"]))
        old_provider = CONFIG.cloud_provider
        if new_provider != old_provider:
            old_preset = CLOUD_PRESETS.get(old_provider, CLOUD_PRESETS["openai"])
            new_preset = CLOUD_PRESETS[new_provider]
            if (not os.environ.get("OPENAI_BASE_URL")
                    and CONFIG.openai_base_url.rstrip("/") == old_preset["base_url"].rstrip("/")):
                CONFIG.openai_base_url = new_preset["base_url"]
            if (not os.environ.get("FREEDOMPILOT_OPENAI_MODEL")
                    and CONFIG.openai_model == old_preset["model"]):
                CONFIG.openai_model = new_preset["model"]
        CONFIG.cloud_provider = new_provider

    if "openai_base_url" in data and not os.environ.get("OPENAI_BASE_URL"):
        v = str(data["openai_base_url"]).strip()
        if v:
            CONFIG.openai_base_url = v.rstrip("/")
    if "openai_model" in data and not os.environ.get("FREEDOMPILOT_OPENAI_MODEL"):
        v = str(data["openai_model"]).strip()
        if v:
            CONFIG.openai_model = v

    # API key: environment wins, then the key stored for this provider.
    env_key = cloud_env_key(CONFIG.cloud_provider)
    saved_key = _saved_cloud_key(data, CONFIG.cloud_provider)
    if env_key:
        CONFIG.openai_api_key = env_key
    elif saved_key:
        CONFIG.openai_api_key = saved_key
    else:
        CONFIG.openai_api_key = ""

    # ---- vision settings ----
    if "vision_provider" in data and not os.environ.get("FREEDOMPILOT_VISION_PROVIDER"):
        raw = str(data["vision_provider"]).strip().lower()
        if raw:
            CONFIG.vision_provider = normalize_vision_provider(raw, default=CONFIG.vision_provider)
    if "vision_model" in data and not os.environ.get("FREEDOMPILOT_VISION_MODEL"):
        CONFIG.vision_model = str(data["vision_model"]).strip()
    if "precision_zoom_model" in data and not os.environ.get("FREEDOMPILOT_PRECISION_ZOOM_MODEL"):
        CONFIG.precision_zoom_model = str(data["precision_zoom_model"] or "").strip()


def apply_cloud_config(
    *,
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    reset_vision: bool = False,
    save: bool = True,
) -> None:
    """Switch the brain to cloud (OpenAI-compatible) and optionally persist the change.

    Keys are stored per provider in ``cloud_api_keys`` (and the active one in
    ``openai_api_key`` for backward compatibility). ``api_key`` is never
    logged or printed by this function.
    """
    data = load_settings()
    keys_map = data.get("cloud_api_keys") if isinstance(data.get("cloud_api_keys"), dict) else {}
    keys_map = {str(k): str(v) for k, v in keys_map.items() if str(v).strip()}
    previous_provider = normalize_cloud_provider(CONFIG.cloud_provider)
    provider_changed = False

    if provider:
        name = normalize_cloud_provider(provider)
        provider_changed = name != previous_provider
        preset = CLOUD_PRESETS[name]
        CONFIG.cloud_provider = name
        CONFIG.openai_base_url = preset["base_url"]
        CONFIG.openai_model = preset["model"]

    if base_url is not None and base_url.strip():
        CONFIG.openai_base_url = base_url.strip().rstrip("/")
    if model is not None and model.strip():
        CONFIG.openai_model = model.strip()

    if api_key is not None:
        key = api_key.strip()
        CONFIG.openai_api_key = key
        if key:
            keys_map[CONFIG.cloud_provider] = key
        else:
            keys_map.pop(CONFIG.cloud_provider, None)
    elif provider_changed:
        # Never reuse another provider's key after switching.
        env_key = cloud_env_key(CONFIG.cloud_provider)
        saved = keys_map.get(CONFIG.cloud_provider, "")
        if not env_key and not saved and CONFIG.cloud_provider in {"openai", "custom"}:
            saved = _saved_cloud_key(data, CONFIG.cloud_provider)
        CONFIG.openai_api_key = env_key or saved

    CONFIG.llm_provider = "openai"
    if reset_vision:
        CONFIG.vision_provider = "openai"
        CONFIG.vision_model = ""

    patch: dict = {"llm_provider": "openai", "cloud_provider": CONFIG.cloud_provider}
    if provider:
        patch["openai_base_url"] = CONFIG.openai_base_url
        patch["openai_model"] = CONFIG.openai_model
    if base_url is not None and base_url.strip():
        patch["openai_base_url"] = CONFIG.openai_base_url
    if model is not None and model.strip():
        patch["openai_model"] = CONFIG.openai_model
    if api_key is not None or provider_changed:
        patch["openai_api_key"] = CONFIG.openai_api_key
        patch["cloud_api_keys"] = keys_map
    if reset_vision:
        patch["vision_provider"] = "openai"
        patch["vision_model"] = ""
    if save:
        save_settings(patch)


def apply_local_brain(*, vision_model: str | None = None, save: bool = True) -> None:
    """Switch brain and vision back to local Ollama."""
    CONFIG.llm_provider = "ollama"
    CONFIG.vision_provider = "ollama"
    CONFIG.vision_model = (vision_model or "qwen3-vl:8b").strip() or "qwen3-vl:8b"
    if save:
        save_settings({
            "llm_provider": "ollama",
            "vision_provider": "ollama",
            "vision_model": CONFIG.vision_model,
        })

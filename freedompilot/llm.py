from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
import uuid
from typing import Any

import requests

# Keep-alive: переиспользуем TCP/TLS-соединение между вызовами модели (экономит ~0.3–0.6 с на каждый шаг).
_HTTP_SESSION = requests.Session()

try:  # GigaChat: сертификат Сбера не проходит стандартную проверку Python (запросы идут с verify=False)
    import urllib3
    from urllib3.exceptions import InsecureRequestWarning
    urllib3.disable_warnings(InsecureRequestWarning)
except Exception:
    pass

from .config import (
    CLOUD_PRESETS,
    CONFIG,
    GIGACHAT_OAUTH_URL,
    GIGACHAT_SCOPE,
    cloud_env_key,
    cloud_is_keyless,
    cloud_preset,
    normalize_cloud_provider,
    normalize_llm_provider,
    normalize_vision_provider,
)

# caches for /api/show info
_SHOW_CACHE: dict[str, dict[str, Any]] = {}

_LOCAL_PROVIDER_ALIASES = {"ollama", "local"}
_CLOUD_PROVIDER_ALIASES = {
    "openai", "cloud", "openai-compatible", "openai_compatible",
    "openrouter", "gemini", "groq", "anthropic",
}


class LLMError(RuntimeError):
    pass


# 429 (лимит запросов) и временные 5xx — частый случай у бесплатных тарифов (например,
# OVHcloud AI Endpoints: ~2 запроса/мин). Повторяем запрос: с паузой Retry-After от
# провайдера (не дольше _RETRY_MAX_WAIT), иначе 2 с и 4 с.
_RETRY_STATUSES = (429, 500, 502, 503, 504)
_RETRY_DEFAULT_WAITS = (2.0, 4.0)
_RETRY_MAX_WAIT = 20.0


def _is_transient_status(status: int) -> bool:
    return status in _RETRY_STATUSES


def _retry_delay(resp: Any, attempt: int) -> float:
    """Пауза перед повтором: Retry-After от провайдера (если есть), иначе 2 с / 4 с."""
    wait = 0.0
    try:
        raw = (resp.headers.get("Retry-After") or "").strip()
    except Exception:
        raw = ""
    if raw:
        try:
            wait = float(raw)
        except ValueError:
            wait = 0.0
    if wait <= 0:
        wait = _RETRY_DEFAULT_WAITS[min(attempt, len(_RETRY_DEFAULT_WAITS) - 1)]
    return max(0.2, min(wait, _RETRY_MAX_WAIT))


# ---------------------------------------------------------------------------
# Ollama helpers (local fallback)
# ---------------------------------------------------------------------------

def list_ollama_models() -> list[str]:
    """Return names of locally available Ollama models (or [] if unavailable)."""
    try:
        resp = requests.get(CONFIG.ollama_url.rstrip("/") + "/api/tags", timeout=5)
        resp.raise_for_status()
        return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        return []


def model_info(model: str) -> dict[str, Any]:
    """Return /api/show payload for an Ollama model (cached)."""
    if model in _SHOW_CACHE:
        return _SHOW_CACHE[model]
    info: dict[str, Any] = {}
    try:
        resp = requests.post(
            CONFIG.ollama_url.rstrip("/") + "/api/show",
            json={"model": model},
            timeout=8,
        )
        if resp.ok:
            info = resp.json() or {}
    except Exception:
        info = {}
    _SHOW_CACHE[model] = info
    return info


def model_capabilities(model: str) -> list[str]:
    info = model_info(model)
    caps = info.get("capabilities")
    if isinstance(caps, list):
        return [str(c).lower() for c in caps]
    return []


def model_supports(model: str, capability: str) -> bool:
    return capability.lower() in model_capabilities(model)


def find_ollama_vision_models() -> list[tuple[str, str]]:
    """Return local Ollama (model, 'ollama') candidates that can see images, best first."""
    out: list[tuple[str, str]] = []
    models = list_ollama_models()
    hints = ("vl", "vision", "llava", "minicpm-v", "moondream", "gemma3", "gemma4", "pixtral", "internvl")

    def _name_looks_vision(name: str) -> bool:
        low = name.lower()
        return any(h in low for h in hints)

    ordered: list[str] = []
    vmodel = (CONFIG.vision_model or "").strip()
    if vmodel and vmodel in models:
        if _name_looks_vision(vmodel) or model_supports(vmodel, "vision") or model_supports(vmodel, "image"):
            ordered.append(vmodel)
    for m in models:
        if m not in ordered and _name_looks_vision(m):
            ordered.append(m)
    if not ordered:
        for m in models:
            if m in ordered:
                continue
            if model_supports(m, "vision") or model_supports(m, "image"):
                ordered.append(m)
    for m in ordered:
        out.append((m, "ollama"))
    return out


# ---------------------------------------------------------------------------
# Cloud "brain" helpers (OpenAI-compatible APIs)
# ---------------------------------------------------------------------------

_CLOUD_MODEL_PREFIXES = (
    "gpt-", "gpt4", "o1", "o3", "o4", "claude", "gemini", "openai/", "anthropic/", "google/",
    "deepseek", "mistral", "grok", "sonar", "command-r", "gigachat-",
)


def is_cloud_vision_name(name: str | None) -> bool:
    """True when the model name looks like a cloud model rather than an Ollama tag."""
    n = (name or "").strip().lower()
    if not n:
        return False
    if n.startswith(("hf.co/", "ollama/")):
        return False
    if "/" in n:
        # OpenRouter / Together / Fireworks etc. use "vendor/model" ids.
        return True
    return any(n == p or n.startswith(p) for p in _CLOUD_MODEL_PREFIXES)


def is_local_ollama_name(name: str | None) -> bool:
    """True when the model name is clearly a local Ollama model (tag or hf.co/ namespace)."""
    n = (name or "").strip().lower()
    if not n:
        return False
    if n.startswith(("hf.co/", "ollama/")):
        return True
    if is_cloud_vision_name(n):
        return False
    if "/" in n:
        return False
    return ":" in n


def detect_provider_for_model(name: str | None, default: str | None = None) -> str:
    """Guess 'openai' (cloud) or 'ollama' (local) for a model name."""
    n = (name or "").strip().lower()
    if not n:
        return "ollama" if (default or "").strip().lower() in _LOCAL_PROVIDER_ALIASES else "openai"
    if n.startswith(("hf.co/", "ollama/")):
        return "ollama"
    if "/" in n:
        return "openai"
    if ":" in n:
        return "ollama"
    if is_cloud_vision_name(n):
        return "openai"
    d = (default or "").strip().lower()
    if d in _LOCAL_PROVIDER_ALIASES:
        return "ollama"
    return "openai"


def active_brain_provider() -> str:
    return normalize_llm_provider(CONFIG.llm_provider)


def active_brain_model() -> str:
    if active_brain_provider() == "openai":
        return (CONFIG.openai_model or "").strip() or cloud_preset()["model"]
    return (CONFIG.model or "").strip()


def brain_provider_title() -> str:
    if active_brain_provider() == "openai":
        return f"облако · {cloud_preset()['title']}"
    return "локально · Ollama"


def has_cloud_key() -> bool:
    return bool((CONFIG.openai_api_key or "").strip()) or cloud_is_keyless()


def cloud_setup_hint() -> str:
    return (
        "Облачный мозг не настроен: не задан API-ключ. "
        "Запустите run.bat — мастер настройки предложит выбрать провайдера и вставить ключ; "
        "или введите /brain key <КЛЮЧ>; или задайте переменную OPENAI_API_KEY "
        "(для OpenRouter/Gemini/Groq/GigaChat/AI Studio — OPENROUTER_API_KEY / GEMINI_API_KEY / GROQ_API_KEY / GIGACHAT_API_KEY / AISTUDIO_API_KEY). "
        "Для GigaChat ключ — «Ключ авторизации» (Authorization Key) из Studio: developers.sber.ru/studio; для GigaChat 3.5 Omni — API-ключ GigaPlatform AI Studio: aistudio.giga.chat/api-keys."
    )


def brain_status_line() -> str:
    """Human-readable brain status without secrets."""
    if active_brain_provider() == "openai":
        key_state = "не требуется" if cloud_is_keyless() else ("задан" if has_cloud_key() else "НЕ ЗАДАН")
        return f"облако · {cloud_preset()['title']} · {active_brain_model()} · ключ {key_state}"
    return f"локально · Ollama · {active_brain_model()}"


def check_brain() -> tuple[bool, str]:
    """Return (ok, message) about the configured brain availability (no network call for cloud)."""
    if active_brain_provider() == "ollama":
        return check_ollama()
    if not has_cloud_key():
        return False, cloud_setup_hint()
    key_state = "не требуется" if cloud_is_keyless() else "задан"
    return (
        True,
        f"Облачный мозг: {cloud_preset()['title']} · модель {active_brain_model()} · "
        f"API {CONFIG.openai_base_url} · ключ {key_state}.",
    )


def list_cloud_models(timeout: int = 15) -> tuple[list[str], str]:
    """Fetch available model ids from an OpenAI-compatible /models endpoint."""
    api_key = (CONFIG.openai_api_key or "").strip()
    if not api_key and not cloud_is_keyless():
        return [], cloud_setup_hint()
    url = (CONFIG.openai_base_url or "").rstrip("/") + "/models"
    is_gigachat = normalize_cloud_provider(CONFIG.cloud_provider) == "gigachat"
    if is_gigachat:
        try:
            token = gigachat_access_token()
        except LLMError as e:
            return [], str(e)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        verify = _gigachat_verify()
    else:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        verify = True
    try:
        resp = requests.get(url, headers=headers, timeout=timeout, verify=verify)
    except Exception as e:
        return [], f"Не удалось получить список моделей: {e}"
    if not resp.ok:
        return [], f"API /models вернул ошибку {resp.status_code}."
    try:
        data = resp.json()
        items = data.get("data") if isinstance(data, dict) else None
        models = sorted({
            str(x.get("id")).strip()
            for x in (items or [])
            if isinstance(x, dict) and x.get("id")
        })
        if is_gigachat:
            # GigaChat отдаёт ещё и эмбеддинги — для мозга/зрения оставляем только чат-модели.
            models = [m for m in models if "embedding" not in m.lower()]
        return models, ""
    except Exception as e:
        return [], f"Некорректный ответ /models: {e}"


def list_brain_models() -> tuple[list[str], str]:
    """List models for the active brain provider (cloud /models or Ollama /api/tags)."""
    if active_brain_provider() == "openai":
        return list_cloud_models()
    models = list_ollama_models()
    if not models:
        return [], "Не удалось получить список моделей Ollama."
    return models, ""


# ---------------------------------------------------------------------------
# Vision model resolution
# ---------------------------------------------------------------------------

def effective_cloud_vision_model() -> str:
    """Cloud model used for vision: explicit cloud override, otherwise the brain model."""
    vm = (CONFIG.vision_model or "").strip()
    if vm and not is_local_ollama_name(vm):
        return vm
    return (CONFIG.openai_model or "").strip() or cloud_preset()["model"]


def find_vision_model() -> list[tuple[str, str]]:
    """Return candidate (model, provider) pairs that can see images, best first."""
    provider = normalize_vision_provider(CONFIG.vision_provider, default="openai")
    out: list[tuple[str, str]] = []
    if provider in {"openai", "auto"} and has_cloud_key():
        out.append((effective_cloud_vision_model(), "openai"))
        if provider == "openai":
            return out
    if provider in {"ollama", "auto"}:
        out.extend(find_ollama_vision_models())
    return out


def resolve_vision_model(
    requested: str | None = None,
    *,
    provider: str | None = None,
) -> tuple[str, str] | None:
    """Pick the best usable (model, provider) for vision, or None.

    Cloud is used when ``provider`` is openai/auto (or the configured
    vision_provider) and a cloud API key is present. Local Ollama is optional.
    """
    raw = (
        provider if provider is not None
        else (CONFIG.vision_provider or CONFIG.llm_provider or "openai")
    )
    raw = (raw or "").strip().lower()
    if raw in _LOCAL_PROVIDER_ALIASES:
        prov = "ollama"
    elif raw == "auto":
        prov = "auto"
    else:
        prov = "openai"

    req = (requested or "").strip()

    if prov == "auto":
        if req:
            detected = detect_provider_for_model(req, default="openai")
            if detected == "openai" and not has_cloud_key():
                return None
            return req, detected
        if has_cloud_key():
            return effective_cloud_vision_model(), "openai"
        cands = find_ollama_vision_models()
        return cands[0] if cands else None

    if prov == "openai":
        if not has_cloud_key():
            return None
        if req and not is_local_ollama_name(req):
            return req, "openai"
        return effective_cloud_vision_model(), "openai"

    # local Ollama
    if req:
        if is_cloud_vision_name(req) and has_cloud_key():
            return req, "openai"
        return req, "ollama"
    cands = find_ollama_vision_models()
    return cands[0] if cands else None


# ---------------------------------------------------------------------------
# Chat completions: Ollama native + OpenAI-compatible cloud
# ---------------------------------------------------------------------------

def _default_timeout(messages: list[dict[str, Any]]) -> int:
    has_images = any(bool(m.get("images")) for m in messages)
    return int(CONFIG.vision_timeout if has_images else CONFIG.llm_timeout)


def _ollama_chat(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float | None = None,
    timeout: int | None = None,
) -> str:
    url = CONFIG.ollama_url.rstrip("/") + "/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": CONFIG.temperature if temperature is None else temperature,
        },
    }
    # Disable slow "thinking" traces for thinking-capable models unless requested.
    if model_supports(model, "thinking"):
        payload["think"] = bool(CONFIG.vision_think)

    req_timeout = timeout or _default_timeout(messages)
    try:
        resp = requests.post(url, json=payload, timeout=req_timeout)
    except requests.ConnectionError as e:
        raise LLMError(
            f"Не удалось подключиться к Ollama по адресу {CONFIG.ollama_url}. "
            f"Убедись, что Ollama запущена (команда: ollama serve) и модель скачана."
        ) from e
    except requests.Timeout as e:
        raise LLMError("Ollama слишком долго отвечает. Попробуй модель поменьше или повтори запрос.") from e
    except Exception as e:
        raise LLMError(f"Ошибка запроса к Ollama: {e}") from e

    if resp.status_code == 404:
        raise LLMError(
            f"Модель '{payload['model']}' не найдена в Ollama. "
            f"Скачай её: ollama pull {payload['model']}"
        )
    if not resp.ok:
        # Some older builds reject unknown "think" field; retry without it.
        if "think" in payload and resp.status_code == 400:
            payload.pop("think", None)
            try:
                resp = requests.post(url, json=payload, timeout=req_timeout)
            except Exception as e:
                raise LLMError(f"Ошибка запроса к Ollama: {e}") from e
        if not resp.ok:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:500]}")

    data = resp.json()
    message = data.get("message") or {}
    content = message.get("content")
    if not content:
        # Sometimes a thinking model puts everything into "thinking" — use it as fallback for JSON.
        content = message.get("thinking")
    if not content:
        raise LLMError(f"Пустой ответ от модели: {json.dumps(data, ensure_ascii=False)[:500]}")
    return content.strip()


def _openai_image_content(text: str, images: list[str]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for img in images:
        b64 = img.split(",", 1)[1] if img.startswith("data:") else img
        parts.append({
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + b64},
        })
    return parts


def _redact(text: str, secret: str) -> str:
    if secret:
        text = text.replace(secret, "***")
    return text


# ---------------------------------------------------------------------------
# GigaChat cloud transport (Sber): OAuth2 client_credentials + REST /v1
# ---------------------------------------------------------------------------

_GIGACHAT_LOCK = threading.Lock()
_GIGACHAT_TOKEN: dict[str, Any] = {"key": "", "token": "", "expires_at": 0.0}
_GIGACHAT_FILES: dict[str, str] = {}


def _gigachat_verify() -> bool:
    return bool(getattr(CONFIG, "gigachat_verify_ssl", False))


def _gigachat_base() -> str:
    return (CONFIG.openai_base_url or CLOUD_PRESETS["gigachat"]["base_url"]).rstrip("/")


def gigachat_access_token(force: bool = False) -> str:
    """Return a valid GigaChat Access token (OAuth2 client_credentials).

    The Authorization Key (stored in ``CONFIG.openai_api_key``) is sent as HTTP
    Basic; the Access token lives ~30 minutes and is cached per key.
    """
    key = (CONFIG.openai_api_key or "").strip()
    if not key:
        raise LLMError(cloud_setup_hint())
    now = time.time()
    with _GIGACHAT_LOCK:
        if (not force and _GIGACHAT_TOKEN.get("key") == key
                and _GIGACHAT_TOKEN.get("token")
                and float(_GIGACHAT_TOKEN.get("expires_at") or 0) > now + 60):
            return str(_GIGACHAT_TOKEN["token"])
        url = (getattr(CONFIG, "gigachat_oauth_url", "") or GIGACHAT_OAUTH_URL).strip()
        scope = (getattr(CONFIG, "gigachat_scope", "") or GIGACHAT_SCOPE).strip()
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": str(uuid.uuid4()),
            "Authorization": "Basic " + key,
        }
        try:
            resp = requests.post(url, headers=headers, data={"scope": scope}, timeout=30,
                                 verify=_gigachat_verify())
        except requests.RequestException as e:
            raise LLMError(f"Не удалось получить Access token GigaChat: {e}") from e
        if not resp.ok:
            detail = _redact((resp.text or "").strip(), key)[:300]
            hint = ""
            if resp.status_code in (400, 401, 403):
                hint = " Проверьте «Ключ авторизации» (Authorization Key): /brain key <КЛЮЧ>."
            raise LLMError(f"GigaChat OAuth вернул ошибку {resp.status_code}: {detail}{hint}")
        try:
            data = resp.json()
            token = str(data.get("access_token") or "").strip()
            raw_exp = float(data.get("expires_at") or 0)
        except Exception as e:
            raise LLMError(f"Некорректный ответ GigaChat OAuth: {e}") from e
        if not token:
            raise LLMError("GigaChat OAuth не вернул access_token.")
        expires_at = raw_exp / 1000.0 if raw_exp > 1e12 else raw_exp
        if expires_at <= now:
            expires_at = now + 1800.0
        _GIGACHAT_TOKEN.update({"key": key, "token": token, "expires_at": expires_at})
        return token


def _gigachat_upload_image(b64: str) -> str:
    """Upload one base64 image to GigaChat /files and return its file id (cached by content)."""
    raw = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    try:
        blob = base64.b64decode(raw)
    except Exception as e:
        raise LLMError(f"Некорректное изображение для GigaChat: {e}") from e
    digest = hashlib.sha1(blob).hexdigest()
    cached = _GIGACHAT_FILES.get(digest)
    if cached:
        return cached
    url = _gigachat_base() + "/files"

    def _upload(token: str):
        return requests.post(
            url,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            files={"file": ("screenshot.jpg", blob, "image/jpeg")},
            data={"purpose": "general"},
            timeout=60,
            verify=_gigachat_verify(),
        )

    token = gigachat_access_token()
    try:
        resp = _upload(token)
        if resp.status_code == 401:
            resp = _upload(gigachat_access_token(force=True))
    except requests.RequestException as e:
        raise LLMError(f"Не удалось загрузить изображение в GigaChat: {e}") from e
    if not resp.ok:
        detail = _redact((resp.text or "").strip(), (CONFIG.openai_api_key or "").strip())[:300]
        raise LLMError(f"GigaChat /files вернул ошибку {resp.status_code}: {detail}")
    try:
        fid = str((resp.json() or {}).get("id") or "").strip()
    except Exception as e:
        raise LLMError(f"Некорректный ответ GigaChat /files: {e}") from e
    if not fid:
        raise LLMError("GigaChat /files не вернул id файла.")
    if len(_GIGACHAT_FILES) >= 32:
        _GIGACHAT_FILES.clear()
    _GIGACHAT_FILES[digest] = fid
    return fid


def _gigachat_chat(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float | None = None,
    timeout: int | None = None,
) -> str:
    """Chat completion through GigaChat (api.giga.chat/v1, Bearer Access token).

    Images are sent the GigaChat way: upload to /files first, then ``attachments``
    on the user message (OpenAI-style image_url is not supported by the API).
    """
    api_key = (CONFIG.openai_api_key or "").strip()
    if not api_key:
        raise LLMError(cloud_setup_hint())
    url = _gigachat_base() + "/chat/completions"

    converted: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        images = m.get("images") or []
        item: dict[str, Any] = {"role": role, "content": str(content or "")}
        if images and role == "user":
            ids = [_gigachat_upload_image(str(img)) for img in images]
            if ids:
                item["attachments"] = ids
        converted.append(item)

    payload: dict[str, Any] = {
        "model": model,
        "messages": converted,
        "temperature": CONFIG.temperature if temperature is None else temperature,
    }
    req_timeout = timeout or _default_timeout(messages)

    def _post(token: str):
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        return requests.post(url, headers=headers, json=payload, timeout=req_timeout,
                             verify=_gigachat_verify())

    def _post_retrying(token: str):
        resp_ = _post(token)
        for attempt in range(len(_RETRY_DEFAULT_WAITS)):
            if resp_.ok or not _is_transient_status(resp_.status_code):
                break
            time.sleep(_retry_delay(resp_, attempt))
            resp_ = _post(token)
        return resp_

    token = gigachat_access_token()
    try:
        resp = _post_retrying(token)
        if resp.status_code == 401:
            token = gigachat_access_token(force=True)
            resp = _post_retrying(token)
        if (not resp.ok and resp.status_code in (400, 422)
                and "temperature" in (resp.text or "").lower()):
            payload.pop("temperature", None)
            resp = _post_retrying(token)
    except requests.RequestException as e:
        raise LLMError(f"Не удалось подключиться к GigaChat API {_gigachat_base()}: {e}") from e

    if not resp.ok:
        detail = _redact((resp.text or "").strip(), api_key)
        if len(detail) > 400:
            detail = detail[:400] + "…"
        hint = ""
        if resp.status_code == 401:
            hint = " Проверьте «Ключ авторизации» (Authorization Key): /brain key <КЛЮЧ>."
        elif resp.status_code == 402:
            hint = " Проверьте баланс/лимиты GigaChat API в Studio."
        elif resp.status_code == 403:
            hint = " Доступ запрещён: проверьте ключ и scope (GIGACHAT_API_PERS)."
        elif resp.status_code == 404:
            hint = f" Модель '{model}' не найдена — смените: /brain model <модель>."
        elif resp.status_code == 429:
            hint = " Слишком много запросов (одновременных потоков) — повторите позже."
        elif resp.status_code in (400, 422):
            hint = " Проверьте имя модели (/brain model <модель>) и поддержку изображений."
        raise LLMError(f"GigaChat API вернул ошибку {resp.status_code}: {detail}{hint}")

    try:
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not content:
            raise LLMError(f"Пустой ответ от GigaChat ({model}).")
        return str(content).strip()
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(f"Некорректный ответ GigaChat API: {e}") from e


def _openai_chat(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float | None = None,
    timeout: int | None = None,
) -> str:
    if normalize_cloud_provider(CONFIG.cloud_provider) == "gigachat":
        return _gigachat_chat(messages, model=model, temperature=temperature, timeout=timeout)
    api_key = (CONFIG.openai_api_key or "").strip()
    if not api_key and not cloud_is_keyless():
        raise LLMError(cloud_setup_hint())
    base = (CONFIG.openai_base_url or cloud_preset()["base_url"]).rstrip("/")
    url = base + "/chat/completions"

    converted: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        images = m.get("images") or []
        if images and role == "user":
            converted.append({"role": role, "content": _openai_image_content(str(content), list(images))})
        else:
            converted.append({"role": role, "content": content})

    payload: dict[str, Any] = {
        "model": model,
        "messages": converted,
        "stream": False,
        "temperature": CONFIG.temperature if temperature is None else temperature,
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if normalize_cloud_provider(CONFIG.cloud_provider) == "openrouter":
        headers["X-Title"] = "FreedomPilot"

    req_timeout = timeout or _default_timeout(messages)

    def _post():
        return _HTTP_SESSION.post(url, headers=headers, json=payload, timeout=req_timeout)

    def _post_retrying():
        resp_ = _post()
        for attempt in range(len(_RETRY_DEFAULT_WAITS)):
            if resp_.ok or not _is_transient_status(resp_.status_code):
                break
            time.sleep(_retry_delay(resp_, attempt))
            resp_ = _post()
        return resp_

    try:
        resp = _post_retrying()
    except requests.ConnectionError as e:
        raise LLMError(
            f"Не удалось подключиться к облачному API {base}: проверьте интернет, прокси или OPENAI_BASE_URL."
        ) from e
    except requests.Timeout as e:
        raise LLMError(f"Облачная модель {model} слишком долго отвечает. Попробуйте ещё раз.") from e
    except Exception as e:
        raise LLMError(f"Ошибка запроса к облачному API: {e}") from e

    # Some models (OpenAI o1/o3, reasoning models) reject "temperature": retry without it.
    if (not resp.ok and resp.status_code in (400, 422)
            and "temperature" in (resp.text or "").lower()):
        payload.pop("temperature", None)
        try:
            resp = _post_retrying()
        except requests.Timeout as e:
            raise LLMError(f"Облачная модель {model} слишком долго отвечает. Попробуйте ещё раз.") from e
        except Exception as e:
            raise LLMError(f"Ошибка запроса к облачному API: {e}") from e

    if not resp.ok:
        detail = _redact((resp.text or "").strip(), api_key)
        if len(detail) > 400:
            detail = detail[:400] + "…"
        hint = ""
        if resp.status_code == 401:
            hint = " Проверьте API-ключ: /brain key <КЛЮЧ>."
        elif resp.status_code == 402:
            hint = " Проверьте баланс/лимиты у провайдера."
        elif resp.status_code == 403:
            hint = " Доступ запрещён: проверьте ключ, регион и доступ к модели."
        elif resp.status_code == 404:
            hint = f" Модель '{model}' не найдена у провайдера — смените: /brain model <модель>."
        elif resp.status_code == 429:
            hint = " Слишком много запросов или исчерпана квота — повторите позже."
        elif resp.status_code in (400, 422):
            hint = " Проверьте имя модели (/brain model <модель>) и поддержку изображений."
        raise LLMError(f"Облачный API вернул ошибку {resp.status_code}: {detail}{hint}")

    try:
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not content:
            if choice.get("finish_reason") == "content_filter":
                raise LLMError("Облачная модель отклонила запрос (content_filter).")
            raise LLMError(f"Пустой ответ от облачной модели {model}.")
        return str(content).strip()
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(f"Некорректный ответ облачного API: {e}") from e


def _resolve_chat_provider(provider: str | None) -> str:
    p = (provider or CONFIG.llm_provider or "openai").strip().lower()
    if p == "auto":
        return "openai" if has_cloud_key() else "ollama"
    return "ollama" if p in _LOCAL_PROVIDER_ALIASES else "openai"


def chat_llm(
    messages: list[dict[str, Any]],
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    timeout: int | None = None,
) -> str:
    """Chat completion through the cloud brain (OpenAI-compatible) or local Ollama.

    Messages may contain an optional ``images`` list of base64 strings (vision).
    """
    p = _resolve_chat_provider(provider)
    if p == "ollama":
        return _ollama_chat(
            messages,
            model=model or CONFIG.model,
            temperature=temperature,
            timeout=timeout,
        )
    return _openai_chat(
        messages,
        model=model or active_brain_model(),
        temperature=temperature,
        timeout=timeout,
    )


def chat(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float | None = None,
    provider: str | None = None,
) -> str:
    """Text chat through the active brain (cloud by default, Ollama when selected)."""
    return chat_llm(
        messages,
        provider=provider,
        model=model,
        temperature=temperature,
    )


def chat_vision(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    provider: str | None = None,
    temperature: float | None = None,
    timeout: int | None = None,
) -> str:
    """Vision chat. Resolves a usable vision model automatically if none passed."""
    req = (model or "").strip()
    if provider:
        raw = provider.strip().lower()
    elif req:
        raw = detect_provider_for_model(req, default=CONFIG.vision_provider or CONFIG.llm_provider)
    else:
        raw = (CONFIG.vision_provider or CONFIG.llm_provider or "openai").strip().lower()

    if raw in _LOCAL_PROVIDER_ALIASES:
        prov = "ollama"
    elif raw == "auto":
        prov = detect_provider_for_model(req, default="openai") if req else "auto"
    else:
        prov = "openai"

    if not req:
        resolved = resolve_vision_model(None, provider=prov)
        if resolved:
            model, prov = resolved
        else:
            if prov == "openai":
                if not has_cloud_key():
                    raise LLMError(cloud_setup_hint())
                model = effective_cloud_vision_model()
            else:
                raise LLMError(
                    "Не найдена локальная vision-модель Ollama. Установите её: ollama pull qwen3-vl:8b "
                    "(или настройте облачный мозг: run.bat --setup-brain)."
                )

    if prov == "openai":
        return _openai_chat(messages, model=model, temperature=temperature, timeout=timeout)
    return _ollama_chat(messages, model=model, temperature=temperature, timeout=timeout)


def check_ollama() -> tuple[bool, str]:
    """Return (ok, message) about Ollama availability."""
    url = CONFIG.ollama_url.rstrip("/") + "/api/tags"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        if not models:
            return False, "Ollama запущена, но моделей нет. Скачай модель: ollama pull qwen3-vl:8b"
        # Check if configured model is present (loose match)
        wanted = CONFIG.model
        has = any(wanted == m or wanted == m.split(":")[0] or m.startswith(wanted + ":") for m in models)
        if has:
            return True, f"Ollama OK. Модель: {CONFIG.model}. Доступны: {', '.join(models[:5])}"
        return False, (
            f"Ollama запущена, но модель '{CONFIG.model}' не найдена. "
            f"Доступны: {', '.join(models[:8])}. Скачай: ollama pull {CONFIG.model}"
        )
    except Exception as e:
        return False, f"Ollama недоступна ({e}). Запусти Ollama и выполни: ollama pull {CONFIG.model}"

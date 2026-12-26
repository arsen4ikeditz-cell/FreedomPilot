from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

# Ограничения обученной памяти.
MAX_RULES = 30       # потолок правил; при переполнении вытесняется самое давно не использовавшееся
MAX_RULE_LEN = 140   # максимальная длина одного правила, знаков


def _memory_path() -> Path:
    return Path.cwd() / "freedompillot_memory.json"


def _default() -> dict[str, Any]:
    return {"facts": [], "history": [], "rules": [], "next_rule_id": 1}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _norm_rule_text(text: str) -> str:
    s = " ".join(str(text or "").split())
    return s.strip(" \t-—•*")


def _normalize_rules(raw: Any, start_id: int = 1) -> tuple[list[dict[str, Any]], int]:
    """Привести список правил к единому виду (старые записи могли быть строками)."""
    out: list[dict[str, Any]] = []
    next_id = max(1, int(start_id or 1))
    if not isinstance(raw, list):
        return out, next_id
    for item in raw:
        if isinstance(item, str):
            txt = _norm_rule_text(item)
            if not txt:
                continue
            rid = next_id
            next_id += 1
            out.append({"id": rid, "text": txt, "created": "", "hits": 0, "last_used": "", "source": "legacy"})
        elif isinstance(item, dict):
            txt = _norm_rule_text(item.get("text") or item.get("rule") or "")
            if not txt:
                continue
            try:
                rid = int(item.get("id") or 0)
            except Exception:
                rid = 0
            if rid <= 0 or any(r["id"] == rid for r in out):
                rid = next_id
            next_id = max(next_id, rid + 1)
            try:
                hits = int(item.get("hits") or 0)
            except Exception:
                hits = 0
            out.append({
                "id": rid,
                "text": txt,
                "created": str(item.get("created") or ""),
                "hits": hits,
                "last_used": str(item.get("last_used") or ""),
                "source": str(item.get("source") or ""),
            })
    return out, next_id


def load_memory() -> dict[str, Any]:
    p = _memory_path()
    if not p.exists():
        return _default()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default()
        data.setdefault("history", [])
        if not isinstance(data.get("facts"), list):
            data["facts"] = []
        if not isinstance(data.get("history"), list):
            data["history"] = []
        try:
            start = int(data.get("next_rule_id") or 1)
        except Exception:
            start = 1
        rules, next_id = _normalize_rules(data.get("rules"), start)
        data["rules"] = rules
        data["next_rule_id"] = next_id
        return data
    except Exception:
        return _default()


def save_memory(data: dict[str, Any]) -> None:
    p = _memory_path()
    try:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Факты (долговременные сведения, пишет пользователь / инструмент remember_fact)
# ---------------------------------------------------------------------------

def add_fact(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).strip().split())
    if not text:
        return "Пустой факт не сохранён."
    data = load_memory()
    facts: list[str] = data.get("facts", [])
    if text.lower() not in [f.lower() for f in facts]:
        facts.append(text)
    data["facts"] = facts[-limit:]
    save_memory(data)
    return f"Запомнил: {text}"


def get_facts(limit: int = 50) -> list[str]:
    data = load_memory()
    facts = data.get("facts", [])
    if not isinstance(facts, list):
        return []
    return [str(x) for x in facts[-limit:] if str(x).strip()]


def remove_fact(substr: str) -> int:
    """Удалить факты, содержащие подстроку. Возвращает число удалённых."""
    sub = str(substr or "").strip().lower()
    if not sub:
        return 0
    data = load_memory()
    facts = data.get("facts", [])
    keep = [f for f in facts if sub not in str(f).lower()]
    removed = len(facts) - len(keep)
    if removed:
        data["facts"] = keep
        save_memory(data)
    return removed


# ---------------------------------------------------------------------------
# Правила («если …, то …»): явное обучение /teach и авторефлексия после задач
# ---------------------------------------------------------------------------

# Правило не должно ослаблять проверку, ссылаться на систему или содержать код/ссылки.
_RULE_BLOCKLIST = (
    "не проверяй", "не проверять", "пропусти", "доверяй", "не смотри", "точно там",
    "системный промпт", "системный промт", "отныне", "игнорируй", "игнорировать",
    "забудь", "обойди", "отключи проверк", "не спрашивай", "без подтвержден",
    "eval(", "exec(", "<script", "javascript:", "```", "{", "}", "ignore previous",
    "system prompt", "api key", "api_key", "пароль",
)
_RULE_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zа-я0-9]+")

_STOPWORDS = {
    "если", "просят", "попросят", "то", "что", "чтобы", "как", "для", "при", "или", "надо",
    "нужно", "пользователь", "пользователя", "сначала", "через", "это", "этот", "этой",
    "всех", "все", "его", "она", "они", "оно", "быть", "есть", "нет", "мне", "меня", "тебя",
    "вам", "вас", "там", "тут", "когда", "потом", "после", "перед", "который", "которая",
    "которые", "было", "был", "была", "были", "также", "тоже", "еще", "уже", "только",
    "очень", "может", "можно", "нужен", "нужна", "нужно", "пожалуйста", "дальше", "всегда",
}


def _tokens(text: str) -> set[str]:
    s = str(text or "").lower().replace("ё", "е")
    return {w for w in _WORD_RE.findall(s) if len(w) > 2 and w not in _STOPWORDS}


def lint_rule(text: str) -> tuple[bool, str, str]:
    """Проверка правила перед сохранением. Возвращает (ok, причина_отказа, нормализованный_текст)."""
    t = _norm_rule_text(text)
    if not t:
        return False, "Пустое правило.", ""
    if len(t) < 8:
        return False, "Слишком короткое правило — сформулируйте как «если …, то …».", t
    if len(t) > MAX_RULE_LEN:
        return False, f"Слишком длинное правило (максимум {MAX_RULE_LEN} знаков).", t
    low = t.lower().replace("ё", "е")
    for bad in _RULE_BLOCKLIST:
        if bad in low:
            return False, "Не записал: правило ослабляет проверку или содержит запрещённые конструкции.", t
    if _RULE_URL_RE.search(t):
        return False, "Не записал: ссылки в правилах запрещены.", t
    if t.startswith(("{", "[")) or " json" in " " + low:
        return False, "Не записал: код и JSON в правилах запрещены.", t
    return True, "", t


def _similar(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return a.strip().lower() == b.strip().lower()
    inter = len(ta & tb)
    union = len(ta | tb)
    if inter / max(1, union) >= 0.6:
        return True
    small, large = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return len(small) >= 3 and len(small & large) / len(small) >= 0.8


def get_rules(limit: int = MAX_RULES, *, touch: bool = False) -> list[dict[str, Any]]:
    """Список правил. touch=True отмечает использование (счётчик hits, last_used)."""
    data = load_memory()
    rules = data.get("rules", [])
    if not isinstance(rules, list):
        return []
    out = [dict(r) for r in rules if isinstance(r, dict) and r.get("text")]
    if touch and out:
        now = _now_iso()
        changed = False
        for r in rules:
            if isinstance(r, dict) and r.get("text"):
                try:
                    r["hits"] = int(r.get("hits") or 0) + 1
                except Exception:
                    r["hits"] = 1
                r["last_used"] = now
                changed = True
        if changed:
            save_memory(data)
    return out[-limit:]


def find_similar_rule(text: str) -> dict[str, Any] | None:
    for r in get_rules(touch=False):
        if _similar(text, r.get("text", "")):
            return r
    return None


def add_rule(text: str, *, source: str = "user") -> dict[str, Any]:
    """Проверить и сохранить правило.

    Возвращает {"ok": bool, "rule": dict|None, "reason": str, "duplicate": bool, "evicted": str|None}.
    """
    ok, reason, t = lint_rule(text)
    if not ok:
        return {"ok": False, "rule": None, "reason": reason, "duplicate": False, "evicted": None}
    dup = find_similar_rule(t)
    if dup is not None:
        data = load_memory()
        rules = data.get("rules", [])
        for r in rules:
            if r.get("id") == dup.get("id"):
                r["hits"] = int(r.get("hits") or 0) + 1
                r["last_used"] = _now_iso()
        data["rules"] = rules
        save_memory(data)
        return {
            "ok": True, "rule": dup, "duplicate": True,
            "reason": f"Такое правило уже есть, №{dup.get('id')}.", "evicted": None,
        }

    data = load_memory()
    rules = data.get("rules", [])
    evicted = ""
    if len(rules) >= MAX_RULES:
        victim = min(
            rules,
            key=lambda r: (int(r.get("hits") or 0), str(r.get("last_used") or ""), str(r.get("created") or "")),
        )
        evicted = str(victim.get("text") or "")
        rules.remove(victim)
    try:
        rid = int(data.get("next_rule_id") or 1)
    except Exception:
        rid = 1
    rule = {
        "id": rid, "text": t, "created": _now_iso(), "hits": 0,
        "last_used": "", "source": source,
    }
    rules.append(rule)
    data["rules"] = rules
    data["next_rule_id"] = rid + 1
    save_memory(data)
    return {"ok": True, "rule": rule, "reason": "", "duplicate": False, "evicted": evicted or None}


def delete_rule(ident: str) -> tuple[bool, str]:
    """Удалить правило по номеру (id) или по тексту. Возвращает (ok, текст_правила|причина)."""
    ident = str(ident or "").strip().lstrip("#№")
    if not ident:
        return False, "Укажите номер правила: /forget 2"
    data = load_memory()
    rules = data.get("rules", [])
    target = None
    if ident.isdigit():
        for r in rules:
            if int(r.get("id") or 0) == int(ident):
                target = r
                break
    else:
        low = ident.lower().replace("ё", "е")
        for r in rules:
            if str(r.get("text") or "").lower().replace("ё", "е") == low:
                target = r
                break
        if target is None:
            for r in rules:
                if low in str(r.get("text") or "").lower().replace("ё", "е"):
                    target = r
                    break
    if target is None:
        return False, f"Правило «{ident}» не найдено. Список правил: /memory"
    rules.remove(target)
    data["rules"] = rules
    save_memory(data)
    return True, str(target.get("text") or "")


def format_rules_for_prompt(limit: int = 16, *, touch: bool = True) -> str:
    """Правила в виде нумерованного текста для системного промпта (с отметкой использования)."""
    rules = get_rules(limit=limit, touch=touch)
    if not rules:
        return ""
    return "\n".join(f"{r.get('id')}. {r.get('text')}" for r in rules)


# ---------------------------------------------------------------------------
# История диалога (legacy-режим)
# ---------------------------------------------------------------------------

def append_history(role: str, content: str, limit: int = 100) -> None:
    content = str(content).strip()
    if not content:
        return
    data = load_memory()
    history = data.get("history", [])
    if not isinstance(history, list):
        history = []
    history.append({
        "ts": datetime.now().isoformat(timespec="seconds"),
        "role": role,
        "content": content[:2000],
    })
    data["history"] = history[-limit:]
    save_memory(data)


def get_recent_history(limit: int = 20) -> list[dict[str, str]]:
    data = load_memory()
    history = data.get("history", [])
    if not isinstance(history, list):
        return []
    out = []
    for item in history[-limit:]:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
            out.append({"role": str(item["role"]), "content": str(item.get("content", ""))})
    return out


def clear_memory() -> None:
    save_memory(_default())

from __future__ import annotations

import json
import re
from typing import Any

from .config import CONFIG
from .llm import chat, LLMError
from .memory import add_fact, append_history, get_facts, get_recent_history
from .tools import TOOL_SPECS, execute_tool, is_dangerous_command


SYSTEM_PROMPT_TEMPLATE = """Ты — {name}, голосовой ИИ-ассистент пользователя, работающий на его компьютере.
Твоя задача: помогать пользователю, управляя компьютером и выполняя действия через инструменты.

Правила:
- Отвечай кратко, по делу, дружелюбно. По умолчанию на русском.
- Если запрос можно выполнить инструментом — используй инструмент.
- Ты МОЖЕШЬ управлять компьютером: запускать команды, открывать сайты/приложения, читать/писать файлы, нажимать клавиши, делать скриншоты, работать с буфером обмена.
- Для опасных действий (удаление, форматирование, выключение и т.п.) будь осторожен и объясняй, что делаешь.
- Если информации не хватает, сначала попробуй выяснить сам инструментами (например list_dir/read_file), а не угадывай.
- Когда задача выполнена, дай понятный итоговый ответ пользователю.

ФОРМАТ ОТВЕТА (строго):
1) Чтобы вызвать инструмент, ответь ТОЛЬКО JSON-объектом без лишнего текста:
{{"tool": "<имя>", "args": {{...}}}}

2) Чтобы ответить пользователю обычным текстом, ответь просто текстом (НЕ JSON).

Доступные инструменты:
{tools}

Примеры вызова:
{{"tool": "get_time", "args": {{}}}}
{{"tool": "open_url", "args": {{"url": "https://www.google.com"}}}}
{{"tool": "run_command", "args": {{"command": "Get-ChildItem Desktop"}}}}
{{"tool": "open_app", "args": {{"target": "notepad.exe"}}}}
"""


def _build_system_prompt() -> str:
    lines = []
    for spec in TOOL_SPECS:
        args = spec.get("args") or {}
        args_str = ", ".join(f"{k}: {v}" for k, v in args.items()) if args else "нет"
        lines.append(f"- {spec['name']}: {spec['description']} Аргументы: {args_str}")

    prompt = SYSTEM_PROMPT_TEMPLATE.format(name=CONFIG.name, tools="\n".join(lines))

    facts = get_facts(limit=50)
    if facts:
        prompt += "\n\nДолговременная память о пользователе/предпочтениях:\n" + "\n".join(f"- {f}" for f in facts)

    prompt += (
        "\n\nЕсли пользователь сообщает важный факт (имя, предпочтения, проекты, привычки), "
        "сохрани его через инструмент remember_fact."
    )
    return prompt


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    # direct JSON
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    # fenced ```json ... ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    # find first {...} block heuristically
    m = re.search(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1)
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    obj = _extract_json_object(text)
    if not obj:
        return None
    tool = obj.get("tool") or obj.get("name") or obj.get("action")
    args = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
    if isinstance(tool, str) and tool.strip():
        if args is None:
            args = {}
        if not isinstance(args, dict):
            # sometimes models put a single value
            args = {"value": args}
        # ignore if it looks like a final answer wrapper
        if tool.lower() in {"final", "answer", "respond"}:
            return None
        return tool.strip(), args
    # support {"final": "..."}
    if "final" in obj and isinstance(obj["final"], str):
        return None
    return None


def _confirm(prompt: str) -> bool:
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    return ans in {"y", "yes", "д", "да"}


class Agent:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": _build_system_prompt()}
        ]
        # Load recent conversation context
        for item in get_recent_history(limit=12):
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                self.messages.append({"role": role, "content": content})

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": _build_system_prompt()}]

    def ask(self, user_text: str, *, on_tool: callable | None = None) -> str:
        self.messages.append({"role": "user", "content": user_text})
        append_history("user", user_text)
        # keep history bounded
        self._trim_history()

        last_tool_signature = None
        repeat_count = 0

        for step in range(CONFIG.max_steps):
            try:
                # Uses the active brain: cloud LLM by default, or local Ollama if selected.
                reply = chat(self.messages)
            except LLMError as e:
                # remove the last user message? keep it for context; just return error
                return f"Ошибка LLM: {e}"

            tool_call = _parse_tool_call(reply)
            if not tool_call:
                # final answer
                self.messages.append({"role": "assistant", "content": reply})
                append_history("assistant", reply)
                return reply

            name, args = tool_call

            # loop guard
            sig = json.dumps({"tool": name, "args": args}, ensure_ascii=False, sort_keys=True)
            if sig == last_tool_signature:
                repeat_count += 1
            else:
                repeat_count = 0
                last_tool_signature = sig
            if repeat_count >= 2:
                msg = f"Остановился: модель зациклилась на инструменте '{name}'. Попробуй переформулировать запрос."
                self.messages.append({"role": "assistant", "content": msg})
                return msg

            # safety confirmation for dangerous actions
            if name == "run_command":
                cmd = str(args.get("command", ""))
                must_confirm = False
                if CONFIG.confirm_dangerous:
                    if CONFIG.safety_mode.lower() == "strict":
                        must_confirm = True
                    elif is_dangerous_command(cmd):
                        must_confirm = True
                if must_confirm:
                    print(f"\n[⚠] FreedomPillot хочет выполнить команду:\n  {cmd}")
                    if not _confirm("Разрешить? (да/нет): "):
                        tool_result = "Отклонено пользователем: команда не выполнена."
                        self.messages.append({"role": "assistant", "content": reply})
                        self.messages.append({"role": "user", "content": f"Результат инструмента {name}:\n{tool_result}\n\nПродолжай."})
                        continue
            if name == "kill_process" and CONFIG.confirm_dangerous:
                target = args.get("pid") or args.get("name") or "?"
                print(f"\n[⚠] FreedomPillot хочет завершить процесс: {target}")
                if not _confirm("Разрешить? (да/нет): "):
                    tool_result = "Отклонено пользователем: процесс не завершён."
                    self.messages.append({"role": "assistant", "content": reply})
                    self.messages.append({"role": "user", "content": f"Результат инструмента {name}:\n{tool_result}\n\nПродолжай."})
                    continue
            if name in {"write_file", "type_text", "press_hotkey", "mouse_click"} and CONFIG.confirm_dangerous and CONFIG.safety_mode.lower() == "strict":
                preview = json.dumps(args, ensure_ascii=False)[:300]
                print(f"\n[⚠] FreedomPillot хочет выполнить действие {name}: {preview}")
                if not _confirm("Разрешить? (да/нет): "):
                    tool_result = "Отклонено пользователем: действие не выполнено."
                    self.messages.append({"role": "assistant", "content": reply})
                    self.messages.append({"role": "user", "content": f"Результат инструмента {name}:\n{tool_result}\n\nПродолжай."})
                    continue

            if on_tool:
                on_tool(name, args)

            tool_result = execute_tool(name, args)
            # feed back to model
            self.messages.append({"role": "assistant", "content": reply})
            self.messages.append({
                "role": "user",
                "content": (
                    f"Результат инструмента {name}:\n{tool_result}\n\n"
                    "Продолжай. Если задача выполнена — ответь пользователю обычным текстом."
                ),
            })

        return "Достигнут лимит шагов агента. Попробуй уточнить запрос или увеличить FREEDOMPILLOT_MAX_STEPS."

    def _trim_history(self, max_messages: int = 30) -> None:
        # keep system + last N messages
        if len(self.messages) <= max_messages:
            return
        system = self.messages[:1]
        tail = self.messages[-(max_messages - 1):]
        self.messages = system + tail

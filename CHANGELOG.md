# Изменения FreedomPilot

## 23.11.2026 — голос Silero aidar (как в промо-ролике)

- Голос по умолчанию заменён на локальный нейроголос **Silero v5_ru (aidar)** — тот же, которым озвучен синий промо-ролик FreedomPilot.
- Добавлен бэкенд `silero` в `freedompilot/tts.py`: модель `v5_ru.pt` (~145 МБ) загружается через `torch.hub` один раз, синтез и воспроизведение работают офлайн; бренд «FreedomPilot» произносится как «ФридомПилот».
- Новые настройки: `tts_backend` по умолчанию `silero`, `silero_speaker` (по умолчанию `aidar`), переменные окружения `FREEDOMPILOT_SILERO_SPEAKER` и `FREEDOMPILOT_SILERO_TORCH_HOME`.
- Команда `/tts silero [aidar|baya|kseniya|xenia|eugene]` (и `/tts` для проверки активного голоса).
- Если `torch` или модель недоступны, озвучка автоматически откатывается на OneCore/SAPI — старый голос продолжает работать.
- Для Silero нужен `torch` (рекомендуется CPU-сборка: `pip install torch --index-url https://download.pytorch.org/whl/cpu`); добавлено описание в `README.md` и на сайт проекта.

from __future__ import annotations

import json
import os
import queue
import threading
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import CONFIG


class STT:
    """Local speech-to-text. Prefers faster-whisper, then local Vosk, then pywhispercpp, then Vosk download."""

    def __init__(self) -> None:
        self.backend: str | None = None
        self.model = None
        self.sample_rate = CONFIG.sample_rate
        self._loaded = False
        self._load_error: str | None = None

    def load(self) -> None:
        if self._loaded:
            return
        if self._load_error:
            raise RuntimeError(self._load_error)

        preferred = (os.environ.get("FREEDOMPILLOT_STT_BACKEND", "").strip().lower() or "")

        def _try_faster_whisper() -> bool:
            try:
                from faster_whisper import WhisperModel  # type: ignore

                print(f"[STT] Загружаю faster-whisper '{CONFIG.whisper_model}' ({CONFIG.whisper_device})...")
                print("[STT] При первом запуске модель скачается — это может занять пару минут.")
                self.model = WhisperModel(
                    CONFIG.whisper_model,
                    device=CONFIG.whisper_device,
                    compute_type=CONFIG.whisper_compute_type,
                )
                self.backend = "faster-whisper"
                self._loaded = True
                print("[STT] Модель распознавания готова (faster-whisper).")
                return True
            except Exception as e:
                print(f"[STT] faster-whisper недоступен: {e}")
                return False

        def _try_pywhispercpp() -> bool:
            try:
                from pywhispercpp.model import Model  # type: ignore

                model_name = CONFIG.whisper_model or "small"
                print(f"[STT] Загружаю pywhispercpp модель '{model_name}'...")
                print("[STT] При первом запуске модель скачается — это может занять пару минут.")
                self.model = Model(
                    model_name,
                    n_threads=max(2, (os.cpu_count() or 4) // 2),
                    print_progress=False,
                    print_realtime=False,
                )
                self.backend = "pywhispercpp"
                self._loaded = True
                print("[STT] Модель распознавания готова (pywhispercpp).")
                return True
            except Exception as e:
                print(f"[STT] pywhispercpp недоступен: {e}")
                return False

        def _try_vosk_local() -> bool:
            local_vosk = _find_local_vosk_model(CONFIG.language)
            if local_vosk is None:
                return False
            try:
                from vosk import Model as VoskModel  # type: ignore

                print(f"[STT] Найдена локальная модель Vosk: {local_vosk}")
                print(f"[STT] Загружаю Vosk модель: {local_vosk}")
                self.model = VoskModel(str(local_vosk))
                self.backend = "vosk"
                self._loaded = True
                print("[STT] Модель распознавания готова (vosk).")
                return True
            except Exception as e:
                print(f"[STT] Не удалось загрузить локальную Vosk модель: {e}")
                return False

        # Explicit preference
        if preferred in {"pywhispercpp", "whispercpp", "whisper"}:
            if _try_pywhispercpp() or _try_faster_whisper() or _try_vosk_local():
                return
        elif preferred in {"vosk"}:
            if _try_vosk_local():
                return
            try:
                self._load_vosk()
                self.backend = "vosk"
                self._loaded = True
                print("[STT] Модель распознавания готова (vosk).")
                return
            except Exception as e:
                self._load_error = f"Не удалось загрузить модель Vosk: {e}"
                raise RuntimeError(self._load_error)
        elif preferred in {"faster-whisper", "faster_whisper"}:
            if _try_faster_whisper() or _try_pywhispercpp() or _try_vosk_local():
                return

        # Default priority
        if _try_faster_whisper():
            return
        if _try_vosk_local():
            return
        if _try_pywhispercpp():
            return

        # Fallback to Vosk (download if needed)
        try:
            self._load_vosk()
        except Exception as e:
            self._load_error = (
                "Не удалось загрузить модель распознавания речи. "
                "Нужен интернет для первой загрузки модели (Vosk ~45 МБ). "
                f"Детали: {e}"
            )
            raise RuntimeError(self._load_error)
        self.backend = "vosk"
        self._loaded = True
        print("[STT] Модель распознавания готова (vosk).")

    def _load_vosk(self) -> None:
        from vosk import Model  # type: ignore

        model_path = _ensure_vosk_model(CONFIG.language)
        print(f"[STT] Загружаю Vosk модель: {model_path}")
        self.model = Model(str(model_path))

    def listen_once(
        self,
        *,
        max_seconds: float = 20.0,
        silence_seconds: float = 1.4,
        min_seconds: float = 0.6,
        energy_threshold: float | None = None,
        on_level: Optional[Callable[[float], None]] = None,
        on_state: Optional[Callable[[str], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> str:
        """Record from mic until silence, then transcribe. Returns text (may be empty).

        ``on_level(0..1)`` receives a normalized RMS level for UI meters, ``on_state``
        receives "listening" / "speech" / "transcribing" and ``stop_event`` cancels.
        """
        import sounddevice as sd  # type: ignore

        self.load()

        def _state(name: str) -> None:
            if on_state is not None:
                try:
                    on_state(name)
                except Exception:
                    pass

        def _level(value: float) -> None:
            if on_level is not None:
                try:
                    on_level(max(0.0, min(1.0, value)))
                except Exception:
                    pass

        def _stopped() -> bool:
            return stop_event is not None and stop_event.is_set()

        q: queue.Queue[np.ndarray] = queue.Queue()
        started = False
        speech_started_at: Optional[float] = None
        last_voice_at: Optional[float] = None
        start_time = time.time()
        frames: list[np.ndarray] = []

        block_duration = 0.1  # seconds

        def callback(indata, frames_count, time_info, status):
            q.put(indata.copy())

        device = _pick_input_device()
        stream_sr = self.sample_rate
        stream = None
        last_err = None
        block_size = int(self.sample_rate * block_duration)
        for sr in [self.sample_rate, 44100, 48000, 32000]:
            try:
                block_size_try = int(sr * block_duration)
                stream = sd.InputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="float32",
                    blocksize=block_size_try,
                    callback=callback,
                    device=device,
                )
                stream_sr = sr
                block_size = block_size_try
                break
            except Exception as e:
                last_err = e
                stream = None
        if stream is None:
            raise RuntimeError(
                f"Не удалось открыть микрофон: {last_err}. "
                "Проверьте, что микрофон подключён и разрешён в Windows (Настройки > Конфиденциальность > Микрофон)."
            )

        print("\n[🎤] Слушаю... (говорите)")
        _state("listening")
        with stream:
            noise_samples: list[float] = []
            calibrated = False
            dynamic_threshold = float(energy_threshold) if energy_threshold is not None else 0.015
            while True:
                now = time.time()
                if _stopped():
                    return ""
                if now - start_time > max_seconds:
                    break
                try:
                    chunk = q.get(timeout=0.2)
                except queue.Empty:
                    continue

                samples = chunk.flatten()
                energy = float(np.sqrt(np.mean(samples ** 2)))
                frames.append(samples)
                _level(energy / 0.12)

                # calibrate noise floor from first ~0.8 sec before speech starts
                if not started and not calibrated:
                    noise_samples.append(energy)
                    if (now - start_time) >= 0.8:
                        if noise_samples and energy_threshold is None:
                            noise_floor = float(np.median(noise_samples))
                            dynamic_threshold = max(0.008, min(0.08, noise_floor * 3.0))
                        calibrated = True
                        print(f"[🎤] Порог шума: {dynamic_threshold:.3f} (говорите сейчас)")

                threshold = dynamic_threshold
                # show level meter periodically
                if int(now * 5) != int((now - 0.1) * 5):
                    bars = int(min(20, energy * 300))
                    meter = "#" * bars + "." * (20 - bars)
                    state = "????" if energy > threshold else "??????"
                    print(f"\r[??] {meter} {energy:.3f} ({state})   ", end="", flush=True)

                if energy > threshold:
                    if not started:
                        started = True
                        speech_started_at = now
                        _state("speech")
                        print("[🎤] Слышу речь...")
                    last_voice_at = now

                if started and last_voice_at is not None:
                    if (now - last_voice_at) >= silence_seconds and (now - (speech_started_at or now)) >= min_seconds:
                        break

                if not started and (now - start_time) > 15:
                    return ""

        if _stopped() or not frames:
            return ""

        audio = np.concatenate(frames).astype(np.float32)
        audio = _trim_silence(audio, stream_sr)

        duration = len(audio) / stream_sr
        if duration < 0.3:
            return ""

        if stream_sr != self.sample_rate:
            audio = _resample(audio, stream_sr, self.sample_rate)

        _state("transcribing")
        if self.backend == "faster-whisper":
            return self._transcribe_faster_whisper(audio)
        if self.backend == "pywhispercpp":
            return self._transcribe_pywhispercpp(audio)
        return self._transcribe_vosk(audio)

    def _transcribe_faster_whisper(self, audio: np.ndarray) -> str:
        assert self.model is not None
        language = None if CONFIG.language == "auto" else CONFIG.language
        segments, _info = self.model.transcribe(
            audio,
            language=language,
            beam_size=5,
            vad_filter=True,
            no_speech_threshold=0.6,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text.lower() in {"субтитры сделал dimatorzok", "спасибо за просмотр!", "thank you."}:
            return ""
        return text

    def _transcribe_pywhispercpp(self, audio: np.ndarray) -> str:
        assert self.model is not None
        audio = np.asarray(audio, dtype=np.float32).flatten()
        language = CONFIG.language or "ru"
        try:
            segments = self.model.transcribe(audio, language=language)
        except TypeError:
            segments = self.model.transcribe(audio)
        parts = []
        for seg in segments or []:
            t = getattr(seg, "text", None)
            if t is None and isinstance(seg, dict):
                t = seg.get("text")
            if t:
                parts.append(str(t).strip())
        text = " ".join(parts).strip()
        if text.lower() in {"субтитры сделал dimatorzok", "спасибо за просмотр!", "thank you."}:
            return ""
        return text

    def _transcribe_vosk(self, audio: np.ndarray) -> str:
        from vosk import KaldiRecognizer  # type: ignore

        assert self.model is not None
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        rec = KaldiRecognizer(self.model, self.sample_rate)
        rec.SetWords(False)
        chunk_size = 4000
        for i in range(0, len(pcm16), chunk_size):
            rec.AcceptWaveform(pcm16[i:i + chunk_size])
        result = json.loads(rec.FinalResult() or "{}")
        text = (result.get("text") or "").strip()
        return text


def _pick_input_device() -> int | None:
    """Pick the best available input device index, or None for default."""
    try:
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        if devices is None:
            return None

        # explicit config
        if CONFIG.mic_device is not None:
            try:
                d = sd.query_devices(int(CONFIG.mic_device))
                if d and int(d.get("max_input_channels", 0) or 0) > 0:
                    print(f"[STT] Использую микрофон из настроек: [{int(CONFIG.mic_device)}] {d.get('name')}")
                    return int(CONFIG.mic_device)
            except Exception:
                print(f"[STT] Микрофон из настроек ({CONFIG.mic_device}) недоступен, выбираю автоматически.")

        # try default input first
        try:
            default_in = sd.default.device[0]
            if default_in is not None and int(default_in) >= 0:
                d = sd.query_devices(int(default_in))
                if d and int(d.get("max_input_channels", 0) or 0) > 0:
                    return int(default_in)
        except Exception:
            pass

        preferred = []
        for i, d in enumerate(devices):
            max_in = int(d.get("max_input_channels", 0) or 0)
            if max_in <= 0:
                continue
            name = str(d.get("name", "")).lower()
            score = 0
            if "микрофон" in name or "microphone" in name or "mic" in name:
                score += 10
            if "realtek" in name:
                score += 2
            if "line" in name or "линия" in name:
                score -= 2
            try:
                host_name = sd.query_hostapis(int(d.get("hostapi", 0))).get("name", "").lower()
            except Exception:
                host_name = ""
            if "wasapi" in host_name:
                score += 3
            if "wdm" in host_name:
                score += 2
            if "mme" in host_name:
                score -= 1
            preferred.append((score, i, d))
        if preferred:
            preferred.sort(key=lambda x: (-x[0], x[1]))
            best = preferred[0]
            print(f"[STT] Использую микрофон: [{best[1]}] {best[2].get('name')}")
            return int(best[1])
        return None
    except Exception:
        return None


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32)
    duration = audio.shape[0] / float(orig_sr)
    target_len = max(1, int(duration * target_sr))
    x_old = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
    x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _trim_silence(audio: np.ndarray, sr: int, threshold: float = 0.008, pad_ms: int = 200) -> np.ndarray:
    if audio.size == 0:
        return audio
    energy = np.abs(audio)
    window = max(1, int(sr * 0.02))
    if len(energy) > window:
        kernel = np.ones(window) / window
        smooth = np.convolve(energy, kernel, mode="same")
    else:
        smooth = energy
    idx = np.where(smooth > threshold)[0]
    if idx.size == 0:
        return audio
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(idx[0]) - pad)
    end = min(len(audio), int(idx[-1]) + pad)
    return audio[start:end]


def _models_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    d = base / "FreedomPillot" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_local_vosk_model(language: str) -> Path | None:
    """Return local Vosk model path if already downloaded, else None."""
    lang = (language or "ru").lower()
    if lang.startswith("en"):
        model_name = "vosk-model-small-en-us-0.15"
    else:
        model_name = "vosk-model-small-ru-0.22"

    env_path = os.environ.get("FREEDOMPILLOT_VOSK_MODEL", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if _is_valid_vosk_model(p):
            return p

    project_models = Path.cwd() / "models"
    for base in [project_models, _models_dir()]:
        if not base.exists():
            continue
        candidate = base / model_name
        if _is_valid_vosk_model(candidate):
            return candidate
        for child in base.iterdir():
            if child.is_dir() and child.name.lower().startswith("vosk-model"):
                if lang.startswith("en") and "en" in child.name.lower() and _is_valid_vosk_model(child):
                    return child
                if not lang.startswith("en") and "ru" in child.name.lower() and _is_valid_vosk_model(child):
                    return child
    return None


def _ensure_vosk_model(language: str) -> Path:
    """Download a small Vosk model if missing. Returns model directory path."""
    lang = (language or "ru").lower()
    if lang.startswith("en"):
        model_name = "vosk-model-small-en-us-0.15"
        urls = [
            "https://huggingface.co/rhasspy/vosk-models/resolve/main/en/vosk-model-small-en-us-0.15.zip",
            "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        ]
    else:
        model_name = "vosk-model-small-ru-0.22"
        urls = [
            "https://huggingface.co/rhasspy/vosk-models/resolve/main/ru/vosk-model-small-ru-0.22.zip",
            "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
        ]

    local = _find_local_vosk_model(language)
    if local is not None:
        return local

    models_dir = _models_dir()
    zip_path = models_dir / f"{model_name}.zip.part"
    final_zip = models_dir / f"{model_name}.zip"
    print(f"[STT] Скачиваю модель распознавания Vosk ({model_name})...")
    last_err = None
    downloaded = False
    for url in urls:
        print(f"[STT] URL: {url}")
        try:
            _download_file(url, zip_path)
            zip_path.replace(final_zip)
            downloaded = True
            break
        except Exception as e:
            last_err = e
            print(f"[STT] Не удалось скачать с этого адреса: {e}")
            try:
                if zip_path.exists():
                    zip_path.unlink()
            except Exception:
                pass
    if not downloaded:
        raise RuntimeError(f"Не удалось скачать модель Vosk. Последняя ошибка: {last_err}")

    try:
        print("[STT] Распаковываю модель...")
        with zipfile.ZipFile(final_zip, "r") as zf:
            zf.extractall(models_dir)
    finally:
        for p in (zip_path, final_zip):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass

    model_path = models_dir / model_name
    if _is_valid_vosk_model(model_path):
        return model_path
    for child in models_dir.iterdir():
        if child.is_dir() and "vosk-model" in child.name and _is_valid_vosk_model(child):
            return child
    raise RuntimeError(f"Не удалось найти распакованную модель Vosk в {models_dir}")


def _is_valid_vosk_model(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    markers = ["conf", "am", "graph", "ivector"]
    return any((path / m).exists() for m in markers)


def _download_file(url: str, dest: Path) -> None:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        downloaded = 0
        last_print = 0.0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if (now - last_print) > 0.5:
                    if total:
                        pct = downloaded * 100 // total
                        mb = downloaded / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        msg = f"\r[STT] Загрузка модели: {pct}% ({mb:.1f}/{total_mb:.1f} MB)"
                    else:
                        mb = downloaded / (1024 * 1024)
                        msg = f"\r[STT] Загрузка модели: {mb:.1f} MB"
                    print(msg, end="", flush=True)
                    last_print = now
    if total:
        print(f"\r[STT] Загрузка модели: 100% ({total / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    else:
        print("\n[??] ??????... (????????)")
        with stream:
            noise_samples: list[float] = []
            calibrated = False
            dynamic_threshold = float(energy_threshold) if energy_threshold is not None else 0.01
            while True:
                now = time.time()
                if now - start_time > max_seconds:
                    break
                try:
                    chunk = q.get(timeout=0.2)
                except queue.Empty:
                    continue

                samples = chunk.flatten()
                energy = float(np.sqrt(np.mean(samples ** 2)))
                frames.append(samples)

                # calibrate noise floor from first ~0.8 sec before speech starts
                if not started and not calibrated:
                    noise_samples.append(energy)
                    if (now - start_time) >= 0.8:
                        if noise_samples and energy_threshold is None:
                            noise_floor = float(np.median(noise_samples))
                            dynamic_threshold = max(0.006, min(0.06, noise_floor * 2.2))
                        calibrated = True
                        print(f"[??] ????? ????: {dynamic_threshold:.3f}. ????????.")

                threshold = dynamic_threshold
                if energy > threshold:
                    if not started:
                        started = True
                        speech_started_at = now
                        print("[??] ????? ????...")
                    last_voice_at = now

                if started and last_voice_at is not None:
                    if (now - last_voice_at) >= silence_seconds and (now - (speech_started_at or now)) >= min_seconds:
                        break

                if not started and (now - start_time) > 20:
                    break

        if not frames:
            return ""

        audio = np.concatenate(frames).astype(np.float32)
        audio = _trim_silence(audio, stream_sr)

        duration = len(audio) / stream_sr
        if duration < 0.3:
            return ""

        if stream_sr != self.sample_rate:
            audio = _resample(audio, stream_sr, self.sample_rate)

        if self.backend == "faster-whisper":
            return self._transcribe_faster_whisper(audio)
        if self.backend == "pywhispercpp":
            return self._transcribe_pywhispercpp(audio)
        return self._transcribe_vosk(audio)

    def _transcribe_faster_whisper(self, audio: np.ndarray) -> str:
        assert self.model is not None
        language = None if CONFIG.language == "auto" else CONFIG.language
        segments, _info = self.model.transcribe(
            audio,
            language=language,
            beam_size=5,
            vad_filter=True,
            no_speech_threshold=0.6,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text.lower() in {"субтитры сделал dimatorzok", "спасибо за просмотр!", "thank you."}:
            return ""
        return text

    def _transcribe_pywhispercpp(self, audio: np.ndarray) -> str:
        assert self.model is not None
        audio = np.asarray(audio, dtype=np.float32).flatten()
        language = CONFIG.language or "ru"
        try:
            segments = self.model.transcribe(audio, language=language)
        except TypeError:
            segments = self.model.transcribe(audio)
        parts = []
        for seg in segments or []:
            t = getattr(seg, "text", None)
            if t is None and isinstance(seg, dict):
                t = seg.get("text")
            if t:
                parts.append(str(t).strip())
        text = " ".join(parts).strip()
        if text.lower() in {"субтитры сделал dimatorzok", "спасибо за просмотр!", "thank you."}:
            return ""
        return text

    def _transcribe_vosk(self, audio: np.ndarray) -> str:
        from vosk import KaldiRecognizer  # type: ignore

        assert self.model is not None
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        rec = KaldiRecognizer(self.model, self.sample_rate)
        rec.SetWords(False)
        chunk_size = 4000
        for i in range(0, len(pcm16), chunk_size):
            rec.AcceptWaveform(pcm16[i:i + chunk_size])
        result = json.loads(rec.FinalResult() or "{}")
        text = (result.get("text") or "").strip()
        return text


def _pick_input_device() -> int | None:
    """Pick the best available input device index, or None for default."""
    try:
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        if devices is None:
            return None

        # explicit config
        if CONFIG.mic_device is not None:
            try:
                d = sd.query_devices(int(CONFIG.mic_device))
                if d and int(d.get("max_input_channels", 0) or 0) > 0:
                    print(f"[STT] Использую микрофон из настроек: [{int(CONFIG.mic_device)}] {d.get('name')}")
                    return int(CONFIG.mic_device)
            except Exception:
                print(f"[STT] Микрофон из настроек ({CONFIG.mic_device}) недоступен, выбираю автоматически.")

        # try default input first
        try:
            default_in = sd.default.device[0]
            if default_in is not None and int(default_in) >= 0:
                d = sd.query_devices(int(default_in))
                if d and int(d.get("max_input_channels", 0) or 0) > 0:
                    return int(default_in)
        except Exception:
            pass

        preferred = []
        for i, d in enumerate(devices):
            max_in = int(d.get("max_input_channels", 0) or 0)
            if max_in <= 0:
                continue
            name = str(d.get("name", "")).lower()
            score = 0
            if "микрофон" in name or "microphone" in name or "mic" in name:
                score += 10
            if "realtek" in name:
                score += 2
            if "line" in name or "линия" in name:
                score -= 2
            try:
                host_name = sd.query_hostapis(int(d.get("hostapi", 0))).get("name", "").lower()
            except Exception:
                host_name = ""
            if "wasapi" in host_name:
                score += 3
            if "wdm" in host_name:
                score += 2
            if "mme" in host_name:
                score -= 1
            preferred.append((score, i, d))
        if preferred:
            preferred.sort(key=lambda x: (-x[0], x[1]))
            best = preferred[0]
            print(f"[STT] Использую микрофон: [{best[1]}] {best[2].get('name')}")
            return int(best[1])
        return None
    except Exception:
        return None


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32)
    duration = audio.shape[0] / float(orig_sr)
    target_len = max(1, int(duration * target_sr))
    x_old = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
    x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _trim_silence(audio: np.ndarray, sr: int, threshold: float = 0.008, pad_ms: int = 200) -> np.ndarray:
    if audio.size == 0:
        return audio
    energy = np.abs(audio)
    window = max(1, int(sr * 0.02))
    if len(energy) > window:
        kernel = np.ones(window) / window
        smooth = np.convolve(energy, kernel, mode="same")
    else:
        smooth = energy
    idx = np.where(smooth > threshold)[0]
    if idx.size == 0:
        return audio
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(idx[0]) - pad)
    end = min(len(audio), int(idx[-1]) + pad)
    return audio[start:end]


def _models_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    d = base / "FreedomPillot" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_local_vosk_model(language: str) -> Path | None:
    """Return local Vosk model path if already downloaded, else None."""
    lang = (language or "ru").lower()
    if lang.startswith("en"):
        model_name = "vosk-model-small-en-us-0.15"
    else:
        model_name = "vosk-model-small-ru-0.22"

    env_path = os.environ.get("FREEDOMPILLOT_VOSK_MODEL", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if _is_valid_vosk_model(p):
            return p

    project_models = Path.cwd() / "models"
    for base in [project_models, _models_dir()]:
        if not base.exists():
            continue
        candidate = base / model_name
        if _is_valid_vosk_model(candidate):
            return candidate
        for child in base.iterdir():
            if child.is_dir() and child.name.lower().startswith("vosk-model"):
                if lang.startswith("en") and "en" in child.name.lower() and _is_valid_vosk_model(child):
                    return child
                if not lang.startswith("en") and "ru" in child.name.lower() and _is_valid_vosk_model(child):
                    return child
    return None


def _ensure_vosk_model(language: str) -> Path:
    """Download a small Vosk model if missing. Returns model directory path."""
    lang = (language or "ru").lower()
    if lang.startswith("en"):
        model_name = "vosk-model-small-en-us-0.15"
        urls = [
            "https://huggingface.co/rhasspy/vosk-models/resolve/main/en/vosk-model-small-en-us-0.15.zip",
            "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        ]
    else:
        model_name = "vosk-model-small-ru-0.22"
        urls = [
            "https://huggingface.co/rhasspy/vosk-models/resolve/main/ru/vosk-model-small-ru-0.22.zip",
            "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
        ]

    local = _find_local_vosk_model(language)
    if local is not None:
        return local

    models_dir = _models_dir()
    zip_path = models_dir / f"{model_name}.zip.part"
    final_zip = models_dir / f"{model_name}.zip"
    print(f"[STT] Скачиваю модель распознавания Vosk ({model_name})...")
    last_err = None
    downloaded = False
    for url in urls:
        print(f"[STT] URL: {url}")
        try:
            _download_file(url, zip_path)
            zip_path.replace(final_zip)
            downloaded = True
            break
        except Exception as e:
            last_err = e
            print(f"[STT] Не удалось скачать с этого адреса: {e}")
            try:
                if zip_path.exists():
                    zip_path.unlink()
            except Exception:
                pass
    if not downloaded:
        raise RuntimeError(f"Не удалось скачать модель Vosk. Последняя ошибка: {last_err}")

    try:
        print("[STT] Распаковываю модель...")
        with zipfile.ZipFile(final_zip, "r") as zf:
            zf.extractall(models_dir)
    finally:
        for p in (zip_path, final_zip):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass

    model_path = models_dir / model_name
    if _is_valid_vosk_model(model_path):
        return model_path
    for child in models_dir.iterdir():
        if child.is_dir() and "vosk-model" in child.name and _is_valid_vosk_model(child):
            return child
    raise RuntimeError(f"Не удалось найти распакованную модель Vosk в {models_dir}")


def _is_valid_vosk_model(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    markers = ["conf", "am", "graph", "ivector"]
    return any((path / m).exists() for m in markers)


def _download_file(url: str, dest: Path) -> None:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        downloaded = 0
        last_print = 0.0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if (now - last_print) > 0.5:
                    if total:
                        pct = downloaded * 100 // total
                        mb = downloaded / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        msg = f"\r[STT] Загрузка модели: {pct}% ({mb:.1f}/{total_mb:.1f} MB)"
                    else:
                        mb = downloaded / (1024 * 1024)
                        msg = f"\r[STT] Загрузка модели: {mb:.1f} MB"
                    print(msg, end="", flush=True)
                    last_print = now
    if total:
        print(f"\r[STT] Загрузка модели: 100% ({total / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    else:
        print()
    print(f"[STT] Модель скачана: {dest.name}")

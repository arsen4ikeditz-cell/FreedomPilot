from __future__ import annotations

import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from .config import CONFIG


_SILERO_MODEL = None
_SILERO_LOCK = threading.Lock()
_SILERO_ERROR = ""
_SILERO_SAMPLE_RATE = 48000


def _load_silero_model():
    """Ленивая загрузка Silero v5_ru через torch.hub (модель кэшируется на диск).

    Голос по умолчанию — aidar: им же озвучен промо-ролик FreedomPilot.
    """
    global _SILERO_MODEL, _SILERO_ERROR
    if _SILERO_MODEL is not None:
        return _SILERO_MODEL
    with _SILERO_LOCK:
        if _SILERO_MODEL is not None:
            return _SILERO_MODEL
        if _SILERO_ERROR:
            raise RuntimeError(_SILERO_ERROR)
        try:
            torch_home = os.environ.get("FREEDOMPILOT_SILERO_TORCH_HOME", "").strip()
            if torch_home:
                os.environ["TORCH_HOME"] = torch_home
            import torch

            torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-models",
                model="silero_tts",
                language="ru",
                speaker="v5_ru",
                trust_repo=True,
                skip_validation=True,
            )
            model.to(torch.device("cpu"))
            _SILERO_MODEL = model
            return model
        except Exception as e:
            _SILERO_ERROR = str(e)
            raise RuntimeError(f"Silero TTS недоступен: {e}") from e


class TTS:
    """TTS backend: Silero (локальный нейроголос aidar), OneCore/SAPI, Edge, ElevenLabs.

    ``interrupt()`` stops the current utterance immediately and drops anything queued;
    a following ``speak()`` starts fresh.
    """

    def __init__(self) -> None:
        self.enabled = CONFIG.tts_enabled
        self._q: "queue.Queue[object]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._proc_lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._gen = 0
        self._speaking = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if not self.enabled:
            self._ready.set()
            return
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="freedompilot-tts", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2)

    def stop(self) -> None:
        self.interrupt()
        self._q.put(None)

    # ------------------------------------------------------------------ state
    def _active(self, gen: int) -> bool:
        with self._state_lock:
            return gen == self._gen

    def _new_gen(self) -> int:
        with self._state_lock:
            self._gen += 1
            return self._gen

    def is_speaking(self) -> bool:
        return self._speaking

    @staticmethod
    def _resolve_waiter(item: object) -> None:
        if isinstance(item, tuple) and item and item[0] == "__WAIT__":
            try:
                item[1].set()  # type: ignore[index]
            except Exception:
                pass

    def _drain_queue(self) -> None:
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return
            self._resolve_waiter(item)

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        self._ready.set()
        while True:
            item = self._q.get()
            if item is None:
                break
            if isinstance(item, tuple) and item and item[0] == "__WAIT__":
                self._resolve_waiter(item)
                continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "__TEXT__":
                gen, text = int(item[1][0]), str(item[1][1])  # type: ignore[index]
                if not self._active(gen):
                    continue
                self._speaking = True
                try:
                    self._speak(text, gen)
                except Exception as e:
                    if self._active(gen):
                        print(f"[TTS] Ошибка озвучки: {e}")
                finally:
                    self._speaking = False
                continue

    @staticmethod
    def _kill_proc(proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()
        except Exception:
            pass

    def _wait_proc(self, proc: subprocess.Popen, gen: int, timeout: float = 180.0) -> None:
        """Wait for ``proc`` while honoring interrupt requests."""
        deadline = time.time() + timeout
        while proc.poll() is None:
            if not self._active(gen):
                self._kill_proc(proc)
                return
            if time.time() > deadline:
                self._kill_proc(proc)
                return
            time.sleep(0.05)

    def _speak(self, text: str, gen: int = 0) -> None:
        if not self._active(gen):
            return
        backend = (CONFIG.tts_backend or "silero").lower().strip()
        print(f"[TTS] Озвучка ({backend}): {text[:100]}", flush=True)
        if backend in {"silero", "aidar", "baya", "kseniya", "xenia", "eugene"}:
            if backend != "silero":
                CONFIG.silero_speaker = backend
            try:
                self._speak_silero(text, gen)
                return
            except Exception as e:
                if self._active(gen):
                    print(f"[TTS] Silero ошибка, fallback на OneCore: {e}", flush=True)
                if not self._active(gen):
                    return
                backend = "onecore"
        if backend == "elevenlabs":
            try:
                self._speak_elevenlabs(text, gen)
                return
            except Exception as e:
                if self._active(gen):
                    print(f"[TTS] ElevenLabs ошибка, fallback на Windows: {e}")
                if not self._active(gen):
                    return
        if backend == "edge":
            try:
                self._speak_edge(text, gen)
                return
            except Exception as e:
                if self._active(gen):
                    print(f"[TTS] Edge TTS ошибка, fallback на Windows: {e}")
                if not self._active(gen):
                    return
        if backend in {"onecore", "pavel", "winrt"}:
            try:
                self._speak_onecore(text, gen)
                return
            except Exception as e:
                if self._active(gen):
                    print(f"[TTS] OneCore ошибка, fallback на SAPI: {e}")
                if not self._active(gen):
                    return
        self._speak_windows(text, gen)

    # ------------------------------------------------------------------ backends
    def _speak_silero(self, text: str, gen: int = 0) -> None:
        import numpy as np
        import sounddevice as sd

        model = _load_silero_model()
        if not self._active(gen):
            return
        speaker = (CONFIG.silero_speaker or "aidar").strip() or "aidar"
        # Бренд по-русски, чтобы Silero не читал латиницу с акцентом.
        prepared = re.sub(r"\bFreedom\s*Pilot\b", "ФридомПилот", text, flags=re.IGNORECASE)
        audio = model.apply_tts(
            text=prepared,
            speaker=speaker,
            sample_rate=_SILERO_SAMPLE_RATE,
            put_accent=True,
            put_yo=False,
        )
        if not self._active(gen):
            return
        arr = audio.detach().cpu().numpy().astype("float32").reshape(-1)
        if arr.size == 0:
            return
        with self._play_lock:
            sd.play(arr, _SILERO_SAMPLE_RATE)
            try:
                while self._active(gen):
                    try:
                        stream = sd.get_stream()
                    except Exception:
                        break
                    if not stream or not stream.active:
                        break
                    time.sleep(0.05)
                if not self._active(gen):
                    try:
                        sd.stop()
                    except Exception:
                        pass
                else:
                    sd.wait()
            finally:
                if not self._active(gen):
                    try:
                        sd.stop()
                    except Exception:
                        pass

    def _speak_onecore(self, text: str, gen: int = 0) -> None:
        script = Path(__file__).with_name("say_onecore.ps1")
        out = Path(tempfile.gettempdir()) / f"freedompilot_tts_{os.getpid()}_{gen}.wav"
        voice = CONFIG.tts_voice_hint or "Pavel"
        # generate wav
        cmd = [
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(script),
            "-Text", text,
            "-Voice", voice,
            "-OutFile", str(out),
        ]
        with self._proc_lock:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._wait_proc(self._proc, gen, timeout=90)
        finally:
            self._kill_proc(self._proc) if not self._active(gen) else None
        if not self._active(gen):
            try:
                out.unlink()
            except Exception:
                pass
            return
        if not out.exists() or out.stat().st_size == 0:
            raise RuntimeError("OneCore TTS не создал аудиофайл")
        # play
        play_cmd = [
            "powershell", "-NoProfile", "-Command",
            f"$p = New-Object Media.SoundPlayer '{str(out)}'; $p.PlaySync()",
        ]
        with self._proc_lock:
            self._proc = subprocess.Popen(play_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._wait_proc(self._proc, gen, timeout=300)
        finally:
            if not self._active(gen):
                self._kill_proc(self._proc)
            try:
                out.unlink()
            except Exception:
                pass

    def _speak_windows(self, text: str, gen: int = 0) -> None:
        safe = text.replace("'", "''")
        rate = max(-10, min(10, int((CONFIG.tts_rate - 170) / 15)))
        voice = (CONFIG.tts_voice_hint or "").replace("'", "''")
        hint = ""
        if voice:
            hint = (
                "try { $v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like '*" + voice + "*' } | "
                "Select-Object -First 1; if ($v) { $s.SelectVoice($v.VoiceInfo.Name) } } catch {}\n"
            )
        script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = {rate}
{hint}if (-not $v) {{
  try {{
    $voices = $s.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo }}
    $ru = $voices | Where-Object {{ $_.Culture.Name -like 'ru*' -or $_.Name -match 'Russian|Irina|Pavel|Dmitry|Natalia' }} | Select-Object -First 1
    if ($ru) {{ $s.SelectVoice($ru.Name) }}
  }} catch {{}}
}}
$s.Speak('{safe}')
"""
        with self._proc_lock:
            self._kill_proc(self._proc)
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        self._wait_proc(self._proc, gen, timeout=300)

    def _speak_edge(self, text: str, gen: int = 0) -> None:
        import asyncio
        import edge_tts

        voice = CONFIG.tts_voice_hint or "ru-RU-DmitryNeural"

        async def _run() -> str:
            communicate = edge_tts.Communicate(text, voice=voice)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
                tmp = f.name
            await communicate.save(tmp)
            return tmp

        if not self._active(gen):
            return
        tmp = asyncio.run(_run())
        if not self._active(gen):
            try:
                os.remove(tmp)
            except Exception:
                pass
            return
        # Play mp3 via Windows Media Player COM (WMP) with cancellation polling
        try:
            import comtypes.client  # type: ignore

            player = comtypes.client.CreateObject("WMPlayer.OCX")
            player.settings.volume = 100
            try:
                player.settings.setMode("loop", False)
            except Exception:
                pass
            player.URL = tmp

            def wmp_play() -> None:
                try:
                    player.controls.play()
                except Exception:
                    pass

            import threading as _th

            _th.Thread(target=wmp_play, daemon=True).start()
            try:
                while self._active(gen) and player.playState not in (1, 8, 11):  # stopped/finished
                    time.sleep(0.1)
                if not self._active(gen):
                    try:
                        player.controls.stop()
                    except Exception:
                        pass
                    return
                while self._active(gen) and player.playState != 1:
                    time.sleep(0.1)
            finally:
                try:
                    player.close()
                except Exception:
                    pass
        except Exception:
            # fallback: ffplay if present
            proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                self._wait_proc(proc, gen, timeout=180)
            finally:
                if not self._active(gen):
                    self._kill_proc(proc)
        try:
            os.remove(tmp)
        except Exception:
            pass

    def _speak_elevenlabs(self, text: str, gen: int = 0) -> None:
        import requests
        import numpy as np
        import sounddevice as sd

        api_key = (CONFIG.elevenlabs_api_key or os.environ.get("ELEVENLABS_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Не задан ELEVENLABS_API_KEY.")
        voice_id = (CONFIG.elevenlabs_voice_id or "EXAVITQu4vr4xnSDxMaL").strip()
        model_id = (CONFIG.elevenlabs_model or "eleven_multilingual_v2").strip()
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_22050"

        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/octet-stream",
        }
        payload = {
            "text": text,
            "model_id": model_id,
        }
        if not self._active(gen):
            return
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"ElevenLabs API {resp.status_code}: {resp.text[:300]}")

        ctype = (resp.headers.get("content-type") or "").lower()
        if "audio" not in ctype and "octet-stream" not in ctype:
            snippet = resp.text[:200].replace("\n", " ")
            raise RuntimeError(f"ElevenLabs вернул не аудио ({ctype}): {snippet}")

        audio = np.frombuffer(resp.content, dtype=np.int16).astype(np.float32) / 32767.0
        if audio.size == 0 or not self._active(gen):
            return
        with self._play_lock:
            sd.play(audio, 22050)
            try:
                while self._active(gen):
                    try:
                        stream = sd.get_stream()
                    except Exception:
                        break
                    if not stream or not stream.active:
                        break
                    time.sleep(0.05)
                if not self._active(gen):
                    try:
                        sd.stop()
                    except Exception:
                        pass
                else:
                    sd.wait()
            finally:
                try:
                    if not self._active(gen):
                        sd.stop()
                except Exception:
                    pass

    # ------------------------------------------------------------------ public API
    def speak(self, text: str, wait: bool = False) -> None:
        if not self.enabled or not text:
            return
        text = text.strip()
        if not text:
            return
        if len(text) > 800:
            text = text[:800] + "..."
        self.start()
        gen = self._new_gen()
        # drop queued items to avoid lag (release their waiters)
        self._drain_queue()
        self._q.put(("__TEXT__", (gen, text)))
        if wait:
            self.wait_until_done(timeout=180)

    def wait_until_done(self, timeout: float = 180) -> None:
        if not self.enabled:
            return
        ev = threading.Event()
        self._q.put(("__WAIT__", ev))
        ev.wait(timeout=timeout)

    def interrupt(self) -> None:
        """Stop current speech immediately and drop queued utterances."""
        if not self.enabled:
            return
        self._new_gen()
        with self._proc_lock:
            self._kill_proc(self._proc)
        self._drain_queue()
        try:
            import sounddevice as sd  # type: ignore

            sd.stop()
        except Exception:
            pass

    def stop(self) -> None:  # type: ignore[override]
        self.interrupt()
        self._q.put(None)

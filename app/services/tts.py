"""별도 Python 환경(`tts_worker/.venv`)의 음성 합성 프로세스를 요청 간 재사용한다."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import subprocess
import wave
from tempfile import TemporaryDirectory
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import HTTPException, Request

from app.core.settings import load_voice_settings

logger = logging.getLogger("uvicorn.error")
TTS_DIR = Path(__file__).resolve().parents[2] / "tts_worker"
GREETING_TEXT = "안녕하세요. 모두에게 힘이 되는 '모두로'의 AI 상담원입니다. 무엇을 도와드릴까요?"


class SpeechWorker:
    def __init__(self):
        self.process = None
        self.lock = asyncio.Lock()

    def _python_path(self) -> Path:
        return TTS_DIR / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def is_available(self) -> bool:
        return self._python_path().is_file() and (TTS_DIR / "worker.py").is_file()

    def _start(self):
        python = self._python_path()
        worker_env = {**os.environ, **load_voice_settings().to_tts_worker_env()}
        return subprocess.Popen(
            [str(python), "-u", str(TTS_DIR / "worker.py")],
            cwd=TTS_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=worker_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    @staticmethod
    def _send(process, text: str, streaming: bool = True) -> None:
        process.stdin.write((json.dumps({"text": text, "streaming": streaming}) + "\n").encode("utf-8"))
        process.stdin.flush()

    @staticmethod
    async def _message(process, deadline, request):
        read = asyncio.create_task(asyncio.to_thread(process.stdout.readline))
        try:
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError
                done, _ = await asyncio.wait({read}, timeout=min(1, remaining))
                if done:
                    message = json.loads(read.result())
                    if not isinstance(message, dict) or "error" in message:
                        raise ValueError("invalid TTS worker response")
                    return message
                if request is not None and await request.is_disconnected():
                    raise HTTPException(409, "음성 재생 요청이 취소됐습니다.")
        finally:
            read.cancel()

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()

    async def warmup(self) -> None:
        try:
            async with self.stream("네, 확인했습니다.", request=None, streaming=True) as (_, frames):
                async for _ in frames:
                    pass
        except HTTPException:
            logger.warning("답변 음성 예열 실패. 다음 음성 요청에서 다시 시도합니다.")
        else:
            logger.info("답변 음성 예열 완료")

    @asynccontextmanager
    async def stream(self, text: str, request: Request | None, streaming: bool):
        async with self.lock:
            if request is not None and await request.is_disconnected():
                raise HTTPException(409, "음성 재생 요청이 취소됐습니다.")
            complete = False
            deadline = asyncio.get_running_loop().time() + max(300, len(text) * 3)
            try:
                if self.process is None or self.process.poll() is not None:
                    self.close()
                    self.process = self._start()
                process = self.process
                await asyncio.to_thread(self._send, process, text, streaming)
                header = await self._message(process, deadline, request)
                rate = header.get("sample_rate")
                if type(rate) is not int or not 8000 <= rate <= 192000:
                    raise ValueError("invalid TTS sample rate")

                # 첫 프레임까지 확인해야 합성 실패를 HTTP 오류로 전달할 수 있다.
                first = await self._message(process, deadline, request)
                first_pcm = self._pcm(first)

                async def audio():
                    nonlocal complete
                    yield first_pcm
                    while True:
                        # 스트리밍 응답이 시작되면 Starlette가 연결 해제를 감시한다.
                        message = await self._message(process, deadline, None if streaming else request)
                        if message.get("done") is True:
                            complete = True
                            return
                        yield self._pcm(message)

                yield rate, audio()
            except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
                logger.warning("음성 합성 프로세스 오류 type=%s", type(exc).__name__)
                raise HTTPException(503, "음성 합성 서비스를 사용할 수 없습니다.") from None
            finally:
                if not complete:
                    self.close()

    @staticmethod
    def _pcm(message):
        pcm = base64.b64decode(message["pcm"], validate=True)
        if not pcm or len(pcm) % 2:
            raise ValueError("invalid 16-bit PCM frame")
        return pcm


# 문구·참조 음성·LoRA 어댑터가 바뀌면 값이 달라져 인사말을 다시 합성하고, 브라우저 캐시도 새 파일을 받는다.
def _greeting_fingerprint(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8"))
    adapter = TTS_DIR / "adapters" / "callcenter"
    ref_dir = TTS_DIR / "ref"
    ref_wav = ref_dir / "ref.wav" if (ref_dir / "ref.wav").is_file() else TTS_DIR.parent / "ref.wav"
    ref_txt = ref_dir / "ref.txt" if (ref_dir / "ref.txt").is_file() else TTS_DIR.parent / "ref.txt"
    for path in (
        ref_wav,
        ref_txt,
        adapter / "lora_config.json",
        TTS_DIR / "worker.py",
    ):
        digest.update(path.read_bytes() if path.is_file() else b"")
    weights = adapter / "lora_weights.safetensors"
    if weights.is_file():
        digest.update(f"{weights.stat().st_size}:{weights.stat().st_mtime_ns}".encode())
    return digest.hexdigest()[:12]


def _prefix(text: str) -> str:
    return "greeting" if text == GREETING_TEXT else "wait"


def _windows_name(text: str) -> str:
    return f"{_prefix(text)}-windows-{hashlib.sha256(text.encode()).hexdigest()[:12]}.wav"


def cached_greeting(directory: Path, text: str = GREETING_TEXT) -> Path | None:
    # Never reuse a different script or override a matching call-center voice.
    for name in (f"{_prefix(text)}-{_greeting_fingerprint(text)}.wav", _windows_name(text)):
        path = directory / name
        if path.is_file():
            return path
    return None


def prepare_windows_greeting(directory: Path, text: str = GREETING_TEXT) -> Path | None:
    """Generate a fixed prompt locally when the custom worker is unavailable."""
    if os.name != "nt":
        return None
    path = directory / _windows_name(text)
    if path.is_file():
        return path
    script = """
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Speech
    $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try {
        $korean = $voice.GetInstalledVoices() | Where-Object {
            $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'ko-KR'
        } | Select-Object -First 1
        if (!$korean) { throw 'No Korean desktop voice installed' }
        $voice.SelectVoice($korean.VoiceInfo.Name)
        $voice.SetOutputToWaveFile($env:GREETING_PATH)
        $voice.Speak($env:GREETING_LINE)
    } finally { $voice.Dispose() }
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as tmp:
            output = Path(tmp).resolve() / "opening.wav"
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                env={**os.environ, "GREETING_PATH": str(output), "GREETING_LINE": text.replace("AI", "에이아이")},
                creationflags=subprocess.CREATE_NO_WINDOW, check=True, timeout=15,
            )
            with wave.open(str(output), "rb") as wav:
                if not wav.getnframes():
                    raise ValueError("empty greeting")
            os.replace(output, path)
        logger.info("Windows 한국어 고정 안내 음성 생성 완료: %s", path.name)
        return path
    except (OSError, subprocess.SubprocessError, wave.Error, EOFError, ValueError) as exc:
        logger.warning("Windows 고정 안내 음성 생성 실패 type=%s", type(exc).__name__)
        return None


# 콜센터 음성 캐시는 인사 문구와 참조 음성, 어댑터가 같을 때만 재사용한다.
async def prepare_greeting_audio(worker: SpeechWorker, directory: Path, text: str = GREETING_TEXT) -> str | None:
    name = f"{_prefix(text)}-{_greeting_fingerprint(text)}.wav"
    path = directory / name
    if not path.is_file():
        try:
            async with worker.stream(text, request=None, streaming=False) as (rate, frames):
                pcm = b"".join([frame async for frame in frames])
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as tmp:
                temporary = Path(tmp) / "line.wav"
                with wave.open(str(temporary), "wb") as wav:
                    wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                os.replace(temporary, path)
        except (HTTPException, OSError) as exc:
            logger.warning("콜센터 고정 안내 음성 합성 실패 type=%s", type(exc).__name__)
            return None
        logger.info("고정 안내 음성 생성 완료: %s", name)
    for old in directory.glob(f"{_prefix(text)}-*.wav"):
        if old != path and not old.name.startswith(f"{_prefix(text)}-windows-"):
            with suppress(OSError):
                old.unlink()
    return name

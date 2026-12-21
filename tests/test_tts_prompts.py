import io
import unittest
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agents.ack_node import make_ack_node
from app.api.tts import router
from app.services.ack_agent import CALL_WAIT_TEXT, FALLBACK_ACKS
from app.services.tts import GREETING_TEXT, cached_greeting, prepare_greeting_audio


class PromptCacheTest(unittest.IsolatedAsyncioTestCase):
    async def test_startup_warms_stream_and_search_even_with_cached_prompts(self):
        from app.main import create_app
        from app.core.settings import VoiceSettings

        runtime = Mock(messages=None)
        runtime.welfares.hybrid.search.return_value = []
        app = create_app(lambda: runtime)
        worker = app.state.speech_worker
        settings = VoiceSettings(enable_tts_warmup=True, enable_rag_warmup=True)
        with (
            patch("app.main.load_voice_settings", return_value=settings),
            patch("app.main.prepare_greeting_audio", return_value="cached.wav"),
            patch.object(worker, "is_available", return_value=True),
            patch.object(worker, "warmup", new_callable=AsyncMock) as warm,
        ):
            async with app.router.lifespan_context(app):
                warm.assert_awaited_once()
                runtime.welfares.hybrid.search.assert_called_once()
        runtime.close.assert_called_once()

    async def test_wait_cache_is_independent_and_skips_worker(self):
        calls = []
        wait = CALL_WAIT_TEXT
        data = b"\x01\x02" * 100

        @asynccontextmanager
        async def stream(text, request, streaming):
            calls.append(text)

            async def frames():
                yield data

            yield 24000, frames()

        worker = SimpleNamespace(stream=stream)
        app = FastAPI()
        app.include_router(router)
        app.state.speech_worker = worker
        with TemporaryDirectory() as tmp, TestClient(app) as client:
            folder = Path(tmp)
            app.state.prompt_dir = folder
            for _ in range(2):
                for line in (GREETING_TEXT, wait):
                    await prepare_greeting_audio(worker, folder, line)
            self.assertEqual(calls, [GREETING_TEXT, wait])
            self.assertNotEqual(cached_greeting(folder), cached_greeting(folder, wait))
            for _ in range(2):
                res = client.post("/tts", json={"text": wait}, headers={"Accept": "audio/x-pcm"})
                self.assertEqual(res.content, data)
                self.assertEqual(res.headers["X-Sample-Rate"], "24000")
            res = client.post("/tts", json={"text": wait})
            with wave.open(io.BytesIO(res.content)) as wav:
                self.assertEqual(wav.readframes(100), data)
            self.assertEqual(calls, [GREETING_TEXT, wait])
            client.post("/tts", json={"text": "일반 답변"})
            self.assertEqual(calls[-1], "일반 답변")

    async def test_wait_caption_matches_voice_only_for_calls(self):
        for kind, call_mode in [("wait", True), ("wait", False), ("empathy", True)]:
            agent = SimpleNamespace(respond=AsyncMock(return_value=SimpleNamespace(kind=kind, text="원래 문구")))
            context = SimpleNamespace(history=[], call_state=None, call_mode=call_mode)
            writer = Mock()
            with patch("app.agents.ack_node.get_stream_writer", return_value=writer):
                decision = Mock()
                decision.analysis.cleaned_text = "막막해요" if kind == "empathy" else "기초연금 신청 방법"
                result = await make_ack_node(agent)({"decision": decision}, SimpleNamespace(context=context))
            if call_mode:
                agent.respond.assert_not_awaited()
                expected = CALL_WAIT_TEXT if kind == "wait" else FALLBACK_ACKS[kind]
            else:
                agent.respond.assert_awaited_once()
                expected = "원래 문구"
            self.assertEqual(result["ack_text"], expected)
            self.assertEqual(writer.call_args.args[0]["text"], expected)

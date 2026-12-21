import asyncio
import unittest
from array import array
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api.call import router, smooth_phrase, split_speech, start_buffer, stream_call
from app.api.static_chat import chat_parts
from app.services.ack_agent import CALL_WAIT_TEXT
from app.services.chat import sse_event


class CallTests(unittest.IsolatedAsyncioTestCase):
    def test_boundaries(self):
        chunks, tail = split_speech('기초생활수급자의 경우 주민센터')
        self.assertEqual(chunks, [])
        self.assertEqual(tail, '기초생활수급자의 경우 주민센터')
        self.assertEqual(split_speech('신청에 필요한 서류는 신분증과 통장 사본입니다.'),
                         (['신청에 필요한 서류는 신분증과 통장 사본입니다.'], ''))
        chunks, tail = split_speech('금액은 1,234.56원이고 010-1234-5678 번호입니다.')
        self.assertEqual(chunks, ['금액은 1,234.56원이고 010-1234-5678 번호입니다.'])
        self.assertFalse(tail)
        self.assertEqual(split_speech('짧은 답변', final=True), (['짧은 답변'], ''))

    def test_wait_for_period_across_deltas(self):
        sentence = '무릎 수술이시라면요, 최대 120만원 지원 받을 수 있어요'
        pending = ''
        for char in sentence:
            chunks, pending = split_speech(pending + char)
            self.assertEqual(chunks, [])
        self.assertEqual(split_speech(pending + '. 다음'), ([sentence + '.'], '다음'))
        self.assertEqual(split_speech(pending, final=True), ([sentence], ''))
        self.assertEqual(split_speech('최대 120.'), ([], '최대 120.'))
        self.assertEqual(split_speech('최대 120.5만원입니다. 네!'), (['최대 120.5만원입니다.', '네!'], ''))
        long = '복지 제도 안내 ' * 15
        parts, tail = split_speech(long)
        self.assertEqual(' '.join(parts + [tail]), long)
        self.assertLessEqual(len(parts[0]), 95)

    async def test_only_phrase_edges_are_smoothed(self):
        async def frames():
            for _ in range(3):
                yield array('h', [12000] * 800).tobytes()
        audio = array('h', b''.join([chunk async for chunk in smooth_phrase(frames(), 8000)]))
        self.assertEqual(len(audio), 2400)
        self.assertEqual((audio[0], audio[-1]), (0, 0))
        self.assertTrue(all(v == 12000 for v in audio[32:-32]))

    async def test_playback_starts_before_sentence_finishes(self):
        generated = []
        async def frames():
            for i in range(25):
                generated.append(i)
                yield bytes(2560)
        audio = smooth_phrase(frames(), 8000, 30)
        first = await anext(audio)
        self.assertEqual(len(generated), 2)
        self.assertEqual(len(first), 5056)
        self.assertEqual(len(first) + sum([len(part) async for part in audio]), 25 * 2560)
        self.assertAlmostEqual(start_buffer(0.8, 1.0, 4.0), 1.1)
        self.assertEqual(start_buffer(0.8, 0.5, 4.0), 0.30)

    def test_socket_overlaps_generation_and_synthesis(self):
        app = FastAPI()
        app.include_router(router)
        runtime = Mock()
        runtime.sessions.get_active_token.return_value = 'token'
        runtime.conversations.get.return_value = SimpleNamespace(id=uuid4(), ended_at=None)
        app.state.get_runtime = lambda: runtime
        spoken = []
        first = asyncio.Event()

        @asynccontextmanager
        async def stream(text, request, streaming):
            spoken.append(text)
            async def frames():
                yield bytes(480)
                yield bytes(480)
                first.set()
            yield 24000, frames()

        async def events():
            yield sse_event('started', {'assistant_message': {'id': str(uuid4())}})
            yield sse_event('ack', {'text': CALL_WAIT_TEXT})
            yield sse_event('delta', {'text': '기초생활수급자의 경우 주민센터를 방문해 주세요. '})
            await asyncio.wait_for(first.wait(), 2)
            yield sse_event('delta', {'text': '신청 가능'})
            yield sse_event('done', {'assistant_message': {
                'status': 'COMPLETED', 'content': '기초생활수급자의 경우 주민센터를 방문해 주세요. 신청 가능합니다.'}})

        app.state.speech_worker = SimpleNamespace(stream=stream)
        runtime.messages.stream = AsyncMock(return_value=events())
        app.state.prompt_dir = 'test'
        with patch('app.api.call._wait_pcm', return_value=(16000, b'wait')), TestClient(app) as client:
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect('/call/stream', headers={'origin': 'https://wrong.test'}):
                    pass
            with client.websocket_connect('/call/stream', headers={'origin': 'http://testserver'}) as ws:
                ws.send_json({'thread_id': str(uuid4()), 'message': '질문'})
                self.assertIn('message_id', ws.receive_json())
                self.assertFalse(ws.receive_json()['pre_response'])
                self.assertEqual(ws.receive_json()['rate'], 24000)
                self.assertEqual(ws.receive_bytes(), bytes(960))
                self.assertIn('message', ws.receive_json())
                self.assertTrue(ws.receive_json()['done'])
                self.assertEqual(ws.receive_json()['rate'], 24000)
                self.assertEqual(ws.receive_bytes(), bytes(960))
                self.assertTrue(ws.receive_json()['finished'])
        self.assertEqual(spoken, ['기초생활수급자의 경우 주민센터를 방문해 주세요.', '신청 가능합니다.'])

    async def test_interrupt_cancels_generation(self):
        mid, cid = uuid4(), uuid4()
        messages = AsyncMock()
        ready = asyncio.Event()
        async def events():
            yield sse_event('started', {'assistant_message': {'id': str(mid)}})
            ready.set()
            await asyncio.Event().wait()
        output = asyncio.create_task(stream_call(AsyncMock(), events(), messages, cid))
        await asyncio.wait_for(ready.wait(), 1)
        output.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await output
        messages.cancel.assert_awaited_once_with(cid, mid)

    async def test_slow_answer_keeps_wait_prompt(self):
        released = asyncio.Event()
        async def events():
            yield sse_event('ack', {'text': CALL_WAIT_TEXT})
            yield ': keep-alive\n\n'
            await released.wait()
            yield sse_event('delta', {'text': '답변'})
        with patch('app.api.static_chat.WAIT_DELAY', 0.01):
            parts = chat_parts(events(), call_mode=True)
            prompt = await asyncio.wait_for(anext(parts), 1)
            self.assertEqual(prompt['message']['content'], CALL_WAIT_TEXT)
            released.set()
            self.assertEqual((await anext(parts))['message']['content'], '답변')
            await parts.aclose()

    async def test_rag_route_does_not_force_wait(self):
        from app.agents.router_node import make_router_node
        from app.agents.graph import CounselGraph

        writer = Mock()
        runtime = SimpleNamespace(context=SimpleNamespace(
            call_mode=True, call_state=SimpleNamespace(service_choices=None), request_id='test'))
        analysis = SimpleNamespace(intent='ask.amount', sentiment='angry')
        decision = SimpleNamespace(action='proceed_rag_amount', should_call_agent=True, analysis=analysis)
        with patch('app.agents.router_node.get_stream_writer', return_value=writer), \
                patch('app.agents.router_node.decide_route', return_value=decision), \
                patch('app.agents.router_node._commit_turn_state'):
            result = await make_router_node(Mock())({'analysis': analysis}, runtime)
        writer.assert_not_called()
        self.assertIsNone(result.get('ack_text'))
        self.assertEqual(CounselGraph._after_router(SimpleNamespace(ack_agent=Mock()), result), 'rag')

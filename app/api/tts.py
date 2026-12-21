"""음성 합성(TTS) HTTP API 라우터."""
from __future__ import annotations

import asyncio
import io
import wave

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services.ack_agent import CALL_WAIT_TEXT
from app.services.tts import cached_greeting


def _wait_pcm(directory):
    path = cached_greeting(directory, CALL_WAIT_TEXT)
    if path is None:
        return None
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or not wav.getnframes():
                return None
            return wav.getframerate(), wav.readframes(wav.getnframes())
    except (OSError, EOFError, wave.Error):
        return None


router = APIRouter(tags=["voice"])


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)


async def speech_audio(body: SpeechRequest, request: Request):
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "읽을 답변이 비어 있습니다.")
    streaming = any(
        media.strip() == "audio/x-pcm" for media in request.headers.get("accept", "").lower().split(",")
    )
    if text == CALL_WAIT_TEXT:
        cached = await asyncio.to_thread(_wait_pcm, request.app.state.prompt_dir)
        if cached:
            rate, pcm = cached

            async def cached_frames():
                yield pcm

            yield rate, cached_frames(), streaming
            return
    async with request.app.state.speech_worker.stream(text, request, streaming) as (rate, frames):
        yield rate, frames, streaming


@router.post("/tts", response_class=Response)
async def synthesize(audio=Depends(speech_audio, scope="request")) -> Response:
    rate, frames, streaming = audio
    headers = {"Cache-Control": "no-store", "Vary": "Accept"}
    if streaming:
        headers["X-Sample-Rate"] = str(rate)
        headers["X-Accel-Buffering"] = "no"
        headers["Cache-Control"] = "no-store, no-transform"
        return StreamingResponse(frames, media_type="audio/x-pcm", headers=headers)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        async for frame in frames:
            wav.writeframesraw(frame)
    return Response(buffer.getvalue(), media_type="audio/wav", headers=headers)

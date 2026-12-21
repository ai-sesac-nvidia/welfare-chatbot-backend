from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse

from app.api.conversations import Conversations, CurrentToken, _not_found
from app.schemas.conversations import ConversationDetailItem
from app.schemas.messages import MessageCreate, MessageGenerationResponse, MessageListResponse, MessageResponse
from app.services.messages import MessageService


router = APIRouter(
    prefix='/api/v1/conversations/{id}/messages',
    tags=['messages'],
)


def owned_conversation(
    id: UUID, token: CurrentToken, conversations: Conversations,
) -> ConversationDetailItem:
    conversation = conversations.get(token, str(id))
    if conversation is None:
        raise _not_found()
    return conversation


OwnedConversation = Annotated[ConversationDetailItem, Depends(owned_conversation)]


def message_service(request: Request) -> MessageService:
    runtime = request.app.state.get_runtime()
    if runtime.messages is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
    return runtime.messages


Messages = Annotated[MessageService, Depends(message_service)]
_STREAM_RESPONSE = {200: {'content': {'text/event-stream': {'schema': {'type': 'string'}}}}}


def _require_open(conversation: ConversationDetailItem) -> None:
    if conversation.ended_at is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail='이미 종료된 대화입니다.')


def _message_not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='메시지를 찾을 수 없습니다.')


async def _generation_response(
    request: Request, response: Response, messages: MessageService, conversation_id: UUID,
    token: str, *, content: str | None = None, regenerate_id: UUID | None = None,
    call_mode: bool = False,
) -> MessageGenerationResponse | StreamingResponse:
    for media_range in request.headers.get('accept', '').split(','):
        media_type, *params = media_range.lower().split(';')
        if media_type.strip() != 'text/event-stream':
            continue
        quality = next((value.strip() for param in params
                        for key, _, value in [param.partition('=')] if key.strip() == 'q'), '1')
        try:
            if not 0 < float(quality) <= 1:
                continue
        except ValueError:
            continue
        events = await messages.stream(conversation_id, token, content=content, regenerate_id=regenerate_id, call_mode=call_mode)
        return StreamingResponse(
            events, media_type='text/event-stream',
            headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no', 'Vary': 'Accept'},
        )
    response.headers['Vary'] = 'Accept'
    return await messages.generate(conversation_id, token, content=content, regenerate_id=regenerate_id, call_mode=call_mode)


@router.post('', response_model=MessageGenerationResponse, responses=_STREAM_RESPONSE)
async def send_message(
    body: MessageCreate, token: CurrentToken, conversation: OwnedConversation, messages: Messages,
    request: Request, response: Response,
) -> MessageGenerationResponse | StreamingResponse:
    _require_open(conversation)
    return await _generation_response(request, response, messages, conversation.id, token, content=body.content, call_mode=body.call_mode)


@router.get('')
def list_messages(conversation: OwnedConversation, messages: Messages) -> MessageListResponse:
    return MessageListResponse(items=messages.list(conversation.id))


@router.get('/{message_id}')
def get_message(
    message_id: UUID, conversation: OwnedConversation, messages: Messages,
) -> MessageResponse:
    message = messages.get(conversation.id, message_id)
    if message is None:
        raise _message_not_found()
    return message


@router.post('/{message_id}/regenerate', response_model=MessageGenerationResponse, responses=_STREAM_RESPONSE)
async def regenerate_message(
    message_id: UUID, token: CurrentToken, conversation: OwnedConversation, messages: Messages,
    request: Request, response: Response,
) -> MessageGenerationResponse | StreamingResponse:
    _require_open(conversation)
    return await _generation_response(request, response, messages, conversation.id, token, regenerate_id=message_id)


@router.post('/{message_id}/cancel', status_code=status.HTTP_204_NO_CONTENT)
async def cancel_message(message_id: UUID, conversation: OwnedConversation, messages: Messages) -> None:
    await messages.cancel(conversation.id, message_id)

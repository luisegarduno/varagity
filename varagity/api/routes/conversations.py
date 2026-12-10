"""Conversation CRUD routes, thin adapters over the conversation store."""

from fastapi import APIRouter, HTTPException, Response

from varagity.api.deps import StoreDep
from varagity.api.routes.groups import group_not_found
from varagity.api.schemas import (
    ConversationCreateRequest,
    ConversationDetailOut,
    ConversationSummaryOut,
    ConversationUpdateRequest,
)

router = APIRouter(tags=["conversations"])


def _not_found(conversation_id: str) -> HTTPException:
    return HTTPException(
        status_code=404,
        detail={
            "code": "conversation_not_found",
            "message": f"No conversation with id {conversation_id!r}",
        },
    )


@router.get("/api/conversations")
def list_conversations(store: StoreDep) -> list[ConversationSummaryOut]:
    """List every conversation, most recently updated first."""
    return [
        ConversationSummaryOut(**summary.model_dump()) for summary in store.list_conversations()
    ]


@router.post("/api/conversations", status_code=201)
def create_conversation(
    payload: ConversationCreateRequest, store: StoreDep
) -> ConversationSummaryOut:
    """Start a conversation.

    Args:
        payload: Optional explicit title (the first chat turn auto-titles
            otherwise).
    """
    return ConversationSummaryOut(**store.create_conversation(payload.title).model_dump())


@router.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str, store: StoreDep) -> ConversationDetailOut:
    """Fetch a full transcript, oldest message first, with each answer's stored sources.

    Raises:
        HTTPException: ``404 conversation_not_found`` for an unknown id.
    """
    detail = store.get_conversation(conversation_id)
    if detail is None:
        raise _not_found(conversation_id)
    return ConversationDetailOut(**detail.model_dump())


@router.patch("/api/conversations/{conversation_id}", status_code=204)
def update_conversation(
    conversation_id: str, payload: ConversationUpdateRequest, store: StoreDep
) -> Response:
    """Move a conversation into a sidebar group, or out of one.

    Deliberately not a re-order: the move never bumps ``updated_at``, so
    the recency-sorted list keeps its order.

    Args:
        payload: The target group (``group_id: null`` ungroups).

    Raises:
        HTTPException: ``404 group_not_found`` for an unknown target group;
            ``404 conversation_not_found`` for an unknown conversation.
    """
    if payload.group_id is not None and not store.group_exists(payload.group_id):
        raise group_not_found(payload.group_id)
    if store.set_conversation_group(conversation_id, payload.group_id) == 0:
        raise _not_found(conversation_id)
    return Response(status_code=204)


@router.delete("/api/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, store: StoreDep) -> Response:
    """Delete a conversation; messages and sources cascade.

    Raises:
        HTTPException: ``404 conversation_not_found`` for an unknown id.
    """
    if store.delete_conversation(conversation_id) == 0:
        raise _not_found(conversation_id)
    return Response(status_code=204)

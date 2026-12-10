"""Conversation-group CRUD routes: the sidebar's folders.

There is no rename: like conversations, a group's identity is its id, and
the GUI offers create/delete only.
"""

from fastapi import APIRouter, HTTPException, Response

from varagity.api.deps import StoreDep
from varagity.api.schemas import GroupCreateRequest, GroupOut

router = APIRouter(tags=["groups"])


def group_not_found(group_id: str) -> HTTPException:
    """Build the structured 404 for an unknown group; the conversation move uses it too."""
    return HTTPException(
        status_code=404,
        detail={
            "code": "group_not_found",
            "message": f"No conversation group with id {group_id!r}",
        },
    )


@router.get("/api/groups")
def list_groups(store: StoreDep) -> list[GroupOut]:
    """List every conversation group, name order, empty ones included."""
    return [GroupOut(**group.model_dump()) for group in store.list_groups()]


@router.post("/api/groups", status_code=201)
def create_group(payload: GroupCreateRequest, store: StoreDep) -> GroupOut:
    """Create a conversation group."""
    return GroupOut(**store.create_group(payload.name).model_dump())


@router.delete("/api/groups/{group_id}", status_code=204)
def delete_group(group_id: str, store: StoreDep) -> Response:
    """Delete a group; its conversations survive, ungrouped.

    Raises:
        HTTPException: ``404 group_not_found`` for an unknown id.
    """
    if store.delete_group(group_id) == 0:
        raise group_not_found(group_id)
    return Response(status_code=204)

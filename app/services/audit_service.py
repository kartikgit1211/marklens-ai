"""Immutable security and operational audit logging helper."""

from __future__ import annotations

import json
from typing import Any

from flask import has_request_context, request
from flask_login import current_user

from app.extensions import db
from app.models import AuditLog, User


def log_event(
    action: str,
    resource_type: str,
    resource_id: str | int | None = None,
    details: dict[str, Any] | None = None,
    actor: User | None = None,
) -> AuditLog:
    """Persist an audit trail entry for authentication, upload, analysis, or admin actions."""
    resolved_actor = actor
    if resolved_actor is None and has_request_context():
        try:
            if current_user and getattr(current_user, "is_authenticated", False):
                resolved_actor = current_user
        except Exception:
            resolved_actor = None

    ip_addr = None
    if has_request_context():
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        ip_addr = forwarded or request.remote_addr

    entry = AuditLog(
        actor_user_id=resolved_actor.id if resolved_actor else None,
        actor_role=resolved_actor.role if resolved_actor else "ANONYMOUS",
        action=action[:80],
        resource_type=resource_type[:60],
        resource_id=str(resource_id)[:60] if resource_id is not None else None,
        details_json=json.dumps(details, default=str) if details else None,
        ip_address=ip_addr[:45] if ip_addr else None,
    )
    db.session.add(entry)
    return entry

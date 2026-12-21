"""Role-based authorization helpers for FastAPI routes."""

from __future__ import annotations

from fastapi import Depends, Header, HTTPException

VALID_ROLES = frozenset({"claimant", "viewer", "adjuster", "reviewer", "admin"})


def get_current_role(
    x_user_role: str | None = Header(default="claimant", alias="X-User-Role"),
) -> str:
    """Extract and validate the caller's role from X-User-Role."""
    role = (x_user_role or "claimant").strip().lower()
    if role not in VALID_ROLES:
        raise HTTPException(status_code=403, detail=f"Unknown role '{role}'.")
    return role


def require_roles(*allowed_roles: str):
    """Return a FastAPI dependency that restricts access to allowed_roles."""
    allowed = frozenset(r.lower() for r in allowed_roles)

    def _check_role(role: str = Depends(get_current_role)) -> str:
        if role not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{role}' is not authorized for this action.",
            )
        return role

    return _check_role

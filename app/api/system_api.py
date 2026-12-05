from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.api.routes import _SNAPSHOT_WORKER
from app.services.backup_service import list_backups, prune_backups

router = APIRouter(prefix="/api")


class PruneRequest(BaseModel):
    keep_daily: int = Field(default=7, ge=1, le=365)
    keep_weekly: int = Field(default=4, ge=1, le=52)
    dry_run: bool = True


@router.get("/backups/status")
def backups_status(request: Request) -> dict[str, Any]:
    config = request.app.state.config
    payload = list_backups()
    payload["policy"] = {
        "mode": getattr(config, "backup_policy", "tiered"),
        "keep_daily": getattr(config, "backup_keep_daily", 7),
        "keep_weekly": getattr(config, "backup_keep_weekly", 4),
    }
    payload["snapshot_worker"] = _SNAPSHOT_WORKER.status()
    return payload


@router.get("/backups/policy")
def backups_policy(request: Request) -> dict[str, Any]:
    config = request.app.state.config
    return {
        "mode": getattr(config, "backup_policy", "tiered"),
        "keep_daily": getattr(config, "backup_keep_daily", 7),
        "keep_weekly": getattr(config, "backup_keep_weekly", 4),
        "note": "可逆元数据操作使用撤销日志；合并、移动、扫描和模型变更使用完整快照。",
    }


@router.post("/backups/prune")
def backups_prune(request: Request, payload: PruneRequest) -> dict[str, Any]:
    config = request.app.state.config
    keep_daily = payload.keep_daily or getattr(config, "backup_keep_daily", 7)
    keep_weekly = payload.keep_weekly or getattr(config, "backup_keep_weekly", 4)
    return prune_backups(
        keep_daily=keep_daily,
        keep_weekly=keep_weekly,
        dry_run=bool(payload.dry_run),
    )

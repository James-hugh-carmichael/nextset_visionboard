from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoteAction(_M):
    type: Literal["note"]
    note: int = Field(ge=0, le=127)
    velocity: int = Field(ge=1, le=127)
    duration_s: float = Field(gt=0)


class CcAction(_M):
    type: Literal["cc"]
    control: int = Field(ge=0, le=127)
    value: int = Field(ge=0, le=127)
    # True: alternate value / 0 on each trigger (state per channel+control).
    toggle: bool = False


class ProgramAction(_M):
    type: Literal["program"]
    program: int = Field(ge=0, le=127)


GestureAction = Annotated[NoteAction | CcAction | ProgramAction, Field(discriminator="type")]


class XCc(_M):
    control: int = Field(ge=0, le=127)
    min_delta: int = Field(ge=1)


class PositionConfig(_M):
    x_cc: XCc


class MappingConfig(_M):
    channel: int = Field(ge=0, le=15)
    gestures: dict[str, GestureAction]
    position: PositionConfig | None = None
    cooldown_s: float = Field(default=0.3, ge=0)


def load_mapping(path: str | Path) -> MappingConfig:
    p = Path(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return MappingConfig.model_validate(data)
    except (ValidationError, yaml.YAMLError) as e:
        raise ValueError(f"Invalid mapping file {p}: {e}") from e

"""Unified high-frequency ASCII Action DSL compatible with Qwen3.8-27B MTP."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ActionKind = Literal[
    "key",
    "hold",
    "keys",
    "click",
    "rclick",
    "mclick",
    "hover",
    "drag",
    "wheel",
    "wait",
    "note",
]

# Canonical key vocabulary (ASCII only, no new tokenizer tokens required).
CANONICAL_KEYS: frozenset[str] = frozenset(
    {*(chr(c) for c in range(ord("A"), ord("Z") + 1))}
    | {*(str(d) for d in range(10))}
    | {*(f"F{i}" for i in range(1, 13))}
    | {
        "TAB",
        "ENTER",
        "ESC",
        "SPACE",
        "BACKSPACE",
        "CAPS",
        "SHIFT",
        "RSHIFT",
        "CTRL",
        "RCTRL",
        "ALT",
        "RALT",
        "LEFT",
        "UP",
        "RIGHT",
        "DOWN",
        "INSERT",
        "DELETE",
        "HOME",
        "END",
        "PAGEUP",
        "PAGEDOWN",
        "PRINTSCREEN",
        "MINUS",
        "EQUALS",
        "LBRACKET",
        "RBRACKET",
        "BACKSLASH",
        "SEMICOLON",
        "APOSTROPHE",
        "GRAVE",
        "COMMA",
        "PERIOD",
        "SLASH",
    }
)

# Windows Virtual-Key (VK) code mapping matching Lumine2-data & Win32 GetAsyncKeyState.
VK_TO_KEY: dict[int, str] = {
    0x08: "BACKSPACE",
    0x09: "TAB",
    0x0D: "ENTER",
    0x10: "SHIFT",
    0x11: "CTRL",
    0x12: "ALT",
    0x14: "CAPS",
    0x1B: "ESC",
    0x20: "SPACE",
    0x21: "PAGEUP",
    0x22: "PAGEDOWN",
    0x23: "END",
    0x24: "HOME",
    0x25: "LEFT",
    0x26: "UP",
    0x27: "RIGHT",
    0x28: "DOWN",
    0x2C: "PRINTSCREEN",
    0x2D: "INSERT",
    0x2E: "DELETE",
    **{code: str(code - 0x30) for code in range(0x30, 0x3A)},  # 0-9
    **{code: chr(code) for code in range(0x41, 0x5B)},  # A-Z
    **{code: str(code - 0x60) for code in range(0x60, 0x6A)},  # Numpad 0-9
    **{code: f"F{code - 0x70 + 1}" for code in range(0x70, 0x7C)},  # F1-F12
    0xA0: "SHIFT",
    0xA1: "RSHIFT",
    0xA2: "CTRL",
    0xA3: "RCTRL",
    0xA4: "ALT",
    0xA5: "RALT",
    0xBA: "SEMICOLON",
    0xBB: "EQUALS",
    0xBC: "COMMA",
    0xBD: "MINUS",
    0xBE: "PERIOD",
    0xBF: "SLASH",
    0xC0: "GRAVE",
    0xDB: "LBRACKET",
    0xDC: "BACKSLASH",
    0xDD: "RBRACKET",
    0xDE: "APOSTROPHE",
}

KEY_TO_VK: dict[str, int] = {
    "BACKSPACE": 0x08,
    "TAB": 0x09,
    "ENTER": 0x0D,
    "SHIFT": 0xA0,
    "RSHIFT": 0xA1,
    "CTRL": 0xA2,
    "RCTRL": 0xA3,
    "ALT": 0xA4,
    "RALT": 0xA5,
    "CAPS": 0x14,
    "ESC": 0x1B,
    "SPACE": 0x20,
    "PAGEUP": 0x21,
    "PAGEDOWN": 0x22,
    "END": 0x23,
    "HOME": 0x24,
    "LEFT": 0x25,
    "UP": 0x26,
    "RIGHT": 0x27,
    "DOWN": 0x28,
    "PRINTSCREEN": 0x2C,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    **{str(d): 0x30 + d for d in range(10)},
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{f"F{i}": 0x70 + i - 1 for i in range(1, 13)},
}

# Default VBA-M / mGBA GBA-to-keyboard mapping used by Pokemon runs.
GBA_TO_KEY: dict[str, str] = {
    "a": "Z",
    "b": "X",
    "up": "UP",
    "down": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "arrowup": "UP",
    "arrowdown": "DOWN",
    "arrowleft": "LEFT",
    "arrowright": "RIGHT",
    "start": "ENTER",
    "select": "BACKSPACE",
    "l": "A",
    "r": "S",
}

_RE_KEY = re.compile(r"^ACT key=([A-Z0-9]+)$")
_RE_HOLD = re.compile(r"^ACT hold=([A-Z0-9]+) (\d+)$")
_RE_KEYS = re.compile(r"^ACT keys=([A-Z0-9]+(?:,[A-Z0-9]+)+) (\d+)$")
_RE_CLICK = re.compile(r"^ACT (click|rclick|mclick)=(\d+),(\d+)$")
_RE_HOVER = re.compile(r"^ACT hover=(\d+),(\d+)$")
_RE_DRAG = re.compile(r"^ACT drag=(\d+),(\d+)->(\d+),(\d+)$")
_RE_WHEEL = re.compile(r"^ACT wheel=(-?\d+)$")
_RE_WAIT = re.compile(r"^ACT wait=(\d+)$")
_RE_NOTE = re.compile(r'^ACT note="([^\n\r"]{1,160})"$')


@dataclass(frozen=True)
class ParsedAction:
    """Validated structured representation of one ACT DSL line."""

    kind: ActionKind
    keys: tuple[str, ...] = ()
    duration_ms: int | None = None
    x1: int | None = None
    y1: int | None = None
    x2: int | None = None
    y2: int | None = None
    wheel_steps: int | None = None
    note_text: str | None = None
    canonical: str = ""

    @property
    def is_mouse(self) -> bool:
        return self.kind in ("click", "rclick", "mclick", "hover", "drag", "wheel")

    @property
    def is_keyboard(self) -> bool:
        return self.kind in ("key", "hold", "keys")

    @property
    def primary_point(self) -> tuple[int, int] | None:
        if self.x1 is not None and self.y1 is not None:
            return (self.x1, self.y1)
        return None


def clamp_norm(val: int) -> int:
    """Clamp normalized screen coordinate into [0, 1000]."""
    return max(0, min(1000, int(val)))


def normalize_point(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    """Normalize pixel coordinate (x, y) in a width x height canvas into [0, 1000]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid canvas size: {width}x{height}")
    nx = clamp_norm(round((float(x) / float(width)) * 1000.0))
    ny = clamp_norm(round((float(y) / float(height)) * 1000.0))
    return nx, ny


def quantize_ms(duration_ms: int, step: int = 50, min_ms: int = 50, max_ms: int = 5000) -> int:
    """Quantize duration in milliseconds cleanly to avoid noisy token fragmentation."""
    q = round(int(duration_ms) / step) * step
    return max(min_ms, min(max_ms, q))


def vk_to_canonical_key(vk: int) -> str | None:
    """Map a Windows Virtual-Key code to a canonical ACT key name."""
    return VK_TO_KEY.get(int(vk))


def gba_buttons_to_dsl(
    buttons: list[str],
    key_map: dict[str, str] | None = None,
    hold_ms: int = 150,
) -> str:
    """Convert GBA button names (e.g. ['a'], ['up']) into canonical ACT DSL."""
    mapping = {**GBA_TO_KEY, **(key_map or {})}
    resolved: list[str] = []
    for raw_btn in buttons:
        norm = str(raw_btn).strip().lower()
        if not norm:
            continue
        mapped = mapping.get(norm)
        if mapped is None:
            upper = norm.upper()
            if upper in CANONICAL_KEYS:
                mapped = upper
        if mapped and mapped in CANONICAL_KEYS and mapped not in resolved:
            resolved.append(mapped)
    if not resolved:
        raise ValueError(f"Cannot map GBA buttons to ACT DSL: {buttons!r}")
    if len(resolved) == 1:
        return format_key_action(resolved[0], hold_ms=0 if hold_ms < 180 else hold_ms)
    return format_keys_action(resolved, duration_ms=max(150, hold_ms))


def format_key_action(key: str, hold_ms: int = 0) -> str:
    k = key.strip().upper()
    if k not in CANONICAL_KEYS:
        raise ValueError(f"Unsupported key: {key!r}")
    if hold_ms >= 180:
        q = quantize_ms(hold_ms, step=50, min_ms=150, max_ms=2000)
        return f"ACT hold={k} {q}"
    return f"ACT key={k}"


def format_keys_action(keys: list[str] | tuple[str, ...], duration_ms: int = 200) -> str:
    cleaned = sorted({str(k).strip().upper() for k in keys if str(k).strip()})
    if not cleaned:
        raise ValueError("Empty key list")
    for k in cleaned:
        if k not in CANONICAL_KEYS:
            raise ValueError(f"Unsupported key: {k!r}")
    if len(cleaned) == 1:
        return format_key_action(cleaned[0], hold_ms=duration_ms if duration_ms >= 180 else 0)
    q = quantize_ms(duration_ms, step=50, min_ms=100, max_ms=2000)
    return f"ACT keys={','.join(cleaned)} {q}"


def format_click_action(nx: int, ny: int, button: str = "left") -> str:
    btn = button.strip().lower()
    prefix = {"left": "click", "right": "rclick", "middle": "mclick"}.get(btn)
    if prefix is None:
        raise ValueError(f"Unsupported mouse button: {button!r}")
    return f"ACT {prefix}={clamp_norm(nx)},{clamp_norm(ny)}"


def format_hover_action(nx: int, ny: int) -> str:
    return f"ACT hover={clamp_norm(nx)},{clamp_norm(ny)}"


def format_drag_action(nx1: int, ny1: int, nx2: int, ny2: int) -> str:
    return (
        f"ACT drag={clamp_norm(nx1)},{clamp_norm(ny1)}"
        f"->{clamp_norm(nx2)},{clamp_norm(ny2)}"
    )


def format_wheel_action(steps: int) -> str:
    s = int(steps)
    if s == 0:
        raise ValueError("Wheel steps must be non-zero")
    s = max(-20, min(20, s))
    return f"ACT wheel={s}"


def format_wait_action(duration_ms: int = 300) -> str:
    q = quantize_ms(duration_ms, step=50, min_ms=50, max_ms=5000)
    return f"ACT wait={q}"


def format_note_action(text: str) -> str:
    cleaned = " ".join(str(text).replace('"', "'").split())[:160]
    if not cleaned:
        raise ValueError("Note text cannot be empty")
    return f'ACT note="{cleaned}"'


def _check_coords(*coords: int) -> None:
    for c in coords:
        if not (0 <= c <= 1000):
            raise ValueError(f"Normalized coordinate {c} outside [0, 1000]")


def validate_action_dsl(text: str) -> ParsedAction:
    """Parse and strictly validate a canonical ACT DSL line."""
    if not isinstance(text, str):
        raise ValueError("Action must be a string")
    line = text.strip()
    if "\n" in line or "\r" in line:
        raise ValueError(f"Action must be single-line: {text!r}")

    if m := _RE_KEY.match(line):
        k = m.group(1)
        if k not in CANONICAL_KEYS:
            raise ValueError(f"Unknown key {k!r}")
        return ParsedAction(kind="key", keys=(k,), canonical=line)

    if m := _RE_HOLD.match(line):
        k, ms = m.group(1), int(m.group(2))
        if k not in CANONICAL_KEYS:
            raise ValueError(f"Unknown key {k!r}")
        if not (100 <= ms <= 5000):
            raise ValueError(f"Hold duration {ms}ms out of bounds [100, 5000]")
        return ParsedAction(kind="hold", keys=(k,), duration_ms=ms, canonical=line)

    if m := _RE_KEYS.match(line):
        ks = tuple(m.group(1).split(","))
        ms = int(m.group(2))
        for k in ks:
            if k not in CANONICAL_KEYS:
                raise ValueError(f"Unknown key {k!r}")
        if len(set(ks)) != len(ks):
            raise ValueError(f"Duplicate keys in {line!r}")
        if not (50 <= ms <= 5000):
            raise ValueError(f"Keys duration {ms}ms out of bounds [50, 5000]")
        return ParsedAction(kind="keys", keys=ks, duration_ms=ms, canonical=line)

    if m := _RE_CLICK.match(line):
        kind, x, y = m.group(1), int(m.group(2)), int(m.group(3))
        _check_coords(x, y)
        return ParsedAction(kind=kind, x1=x, y1=y, canonical=line)  # type: ignore[arg-type]

    if m := _RE_HOVER.match(line):
        x, y = int(m.group(1)), int(m.group(2))
        _check_coords(x, y)
        return ParsedAction(kind="hover", x1=x, y1=y, canonical=line)

    if m := _RE_DRAG.match(line):
        x1, y1, x2, y2 = (int(m.group(i)) for i in range(1, 5))
        _check_coords(x1, y1, x2, y2)
        return ParsedAction(kind="drag", x1=x1, y1=y1, x2=x2, y2=y2, canonical=line)

    if m := _RE_WHEEL.match(line):
        steps = int(m.group(1))
        if steps == 0 or abs(steps) > 50:
            raise ValueError(f"Wheel steps {steps} invalid")
        return ParsedAction(kind="wheel", wheel_steps=steps, canonical=line)

    if m := _RE_WAIT.match(line):
        ms = int(m.group(1))
        if not (50 <= ms <= 10000):
            raise ValueError(f"Wait duration {ms}ms out of bounds")
        return ParsedAction(kind="wait", duration_ms=ms, canonical=line)

    if m := _RE_NOTE.match(line):
        return ParsedAction(kind="note", note_text=m.group(1), canonical=line)

    raise ValueError(f"Invalid ACT DSL syntax: {line!r}")

"""Headless WSL vbam-headless environment and deterministic GBA input translators."""

from __future__ import annotations

import json
import math
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from flywheel.action_dsl import ParsedAction

# Exact GBA hardware refresh rate: 16,777,216 cycles/sec / 280,896 cycles/frame (~59.7275 fps).
GBA_FPS: float = 16777216.0 / 280896.0
# Native vbam-headless C protocol rejects held > 15 or gap > 60 in a single STEP command.
MAX_HELD_FRAMES_PER_STEP: int = 15
MAX_GAP_FRAMES_PER_STEP: int = 60

# Keyboard-space (VBA-M default) -> vbam-headless bitmask.
GBA_KEY_BITS: dict[str, int] = {
    "Z": 1,
    "X": 2,
    "BACKSPACE": 4,
    "ENTER": 8,
    "RIGHT": 16,
    "LEFT": 32,
    "UP": 64,
    "DOWN": 128,
}

# Unambiguous navigation/system synonyms in uppercase.
_UNAMBIGUOUS_ALIASES: dict[str, str] = {
    "RETURN": "ENTER",
    "START": "ENTER",
    "SELECT": "BACKSPACE",
    "ARROWUP": "UP",
    "ARROWDOWN": "DOWN",
    "ARROWLEFT": "LEFT",
    "ARROWRIGHT": "RIGHT",
}

# Explicit GBA-button aliases when caller passes logical GBA button names (e.g. 'a', 'b').
_GBA_BUTTON_ALIASES: dict[str, str] = {
    "A": "Z",
    "B": "X",
}

_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def win_to_wsl_path(path: Path | str) -> str:
    """Convert a Windows path like G:\\AI\\... into a WSL /mnt/g/AI/... path."""
    raw = str(path).strip()
    if raw.startswith("/"):
        return raw
    resolved = str(Path(raw).resolve())
    match = _WIN_DRIVE_RE.match(resolved)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return raw.replace("\\", "/")


def keys_to_gba_mask(keys: Sequence[str], *, gba_aliases: bool = False) -> int:
    """Convert a sequence of key names into a vbam-headless integer bitmask."""
    mask = 0
    for raw_key in keys:
        norm = str(raw_key).strip().upper()
        if not norm:
            continue
        norm = _UNAMBIGUOUS_ALIASES.get(norm, norm)
        if gba_aliases:
            norm = _GBA_BUTTON_ALIASES.get(norm, norm)
        mask |= GBA_KEY_BITS.get(norm, 0)
    return mask


def ms_to_gba_frames(ms: int, min_frames: int = 1, max_frames: int = 180) -> int:
    """Quantize milliseconds to integer GBA frames cleanly within bounds."""
    frames = math.ceil((float(ms) * GBA_FPS) / 1000.0)
    return max(min_frames, min(max_frames, int(frames)))


def _split_single_bit_masks(mask: int) -> list[int]:
    """Decompose a GBA button bitmask into single-bit masks in deterministic bit order."""
    clean = int(mask) & 0x1FF
    bits: list[int] = []
    bit = 1
    while bit <= clean:
        if clean & bit:
            bits.append(bit)
        bit <<= 1
    return bits


def lumine_slices_to_steps(
    slices: Sequence[tuple[tuple[int, int, int], Sequence[str]]],
    frames_per_slice: int = 2,
) -> list[tuple[int, int, int]]:
    """Convert Lumine 2 6x33ms slices into coalesced (mask, held, gap) GBA frame steps."""
    if not slices:
        return [(0, 0, frames_per_slice * 6)]

    steps: list[tuple[int, int, int]] = []
    cur_mask: int | None = None
    cur_count = 0

    for _, keys in slices:
        mask = keys_to_gba_mask(keys, gba_aliases=False)
        if cur_mask is None:
            cur_mask = mask
            cur_count = frames_per_slice
        elif mask == cur_mask:
            cur_count += frames_per_slice
        else:
            steps.append((cur_mask, cur_count, 0) if cur_mask != 0 else (0, 0, cur_count))
            cur_mask = mask
            cur_count = frames_per_slice

    if cur_mask is not None and cur_count > 0:
        steps.append((cur_mask, cur_count, 0) if cur_mask != 0 else (0, 0, cur_count))

    return steps


def act_dsl_to_steps(
    parsed: ParsedAction,
    *,
    tap_hold_frames: int = 6,
    tap_gap_frames: int = 14,
    hold_gap_frames: int = 10,
) -> tuple[list[tuple[int, int, int]], bool]:
    """Translate a parsed Qwen4 ACT DSL instruction into (steps, is_noop)."""
    if parsed.kind == "key":
        mask = keys_to_gba_mask(parsed.keys, gba_aliases=False)
        if mask != 0:
            return [(mask, tap_hold_frames, tap_gap_frames)], False
        return [(0, 0, tap_gap_frames)], True

    if parsed.kind in ("hold", "keys"):
        mask = keys_to_gba_mask(parsed.keys, gba_aliases=False)
        held = ms_to_gba_frames(parsed.duration_ms or 200, min_frames=4, max_frames=120)
        if mask != 0:
            return [(mask, held, hold_gap_frames)], False
        return [(0, 0, hold_gap_frames)], True

    if parsed.kind == "wait":
        frames = ms_to_gba_frames(parsed.duration_ms or 300, min_frames=6, max_frames=180)
        return [(0, 0, frames)], True

    # Mouse / note / non-GBA outputs advance minimal frames as a no-op.
    return [(0, 0, 6)], True


class VbamHeadlessEnv:
    """Line-protocol driver over `vbam-headless` inside WSL with non-blocking timeout reads."""

    def __init__(
        self,
        *,
        vbam_binary: str,
        rom_path: Path | str,
        state_path: Path | str,
        output_dir: Path | str,
        wsl_distro: str = "Ubuntu-24.04",
        command_timeout: float = 15.0,
    ) -> None:
        self.vbam_binary = str(vbam_binary)
        self.rom_path = Path(rom_path)
        self.state_path = Path(state_path)
        self.output_dir = Path(output_dir)
        self.wsl_distro = str(wsl_distro)
        self.command_timeout = float(command_timeout)

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: list[str] = []
        self._serial = 0
        self._frame_count = 0
        self._closed = False

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def __enter__(self) -> "VbamHeadlessEnv":
        self.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def start(self) -> dict[str, Any]:
        """Copy state snapshot cleanly and boot vbam-headless in WSL."""
        if self._proc is not None:
            return {"frames": self._frame_count}
        if not self.rom_path.is_file():
            raise FileNotFoundError(f"GBA ROM not found: {self.rom_path}")
        if not self.state_path.is_file():
            raise FileNotFoundError(f"SGM save state not found: {self.state_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        local_state = self.output_dir / "initial.sgm"
        shutil.copy2(self.state_path, local_state)

        cmd = [
            "wsl.exe",
            "-d",
            self.wsl_distro,
            "--",
            self.vbam_binary,
            win_to_wsl_path(self.rom_path),
            win_to_wsl_path(local_state),
            win_to_wsl_path(self.output_dir),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        threading.Thread(
            target=self._pump_stream,
            args=(self._proc.stdout, self._stdout_queue),
            daemon=True,
        ).start()
        threading.Thread(
            target=self._pump_stderr,
            args=(self._proc.stderr,),
            daemon=True,
        ).start()

        ready = self._await_reply(expected_id=0)
        if ready.get("protocol") != 1:
            self.close()
            raise RuntimeError(f"Unsupported vbam-headless protocol: {ready!r}")
        self._frame_count = int(ready["frames"])
        return ready

    def _pump_stream(self, stream: Any, target: queue.Queue[str | None]) -> None:
        try:
            for line in iter(stream.readline, ""):
                target.put(line.rstrip("\r\n"))
        finally:
            target.put(None)

    def _pump_stderr(self, stream: Any) -> None:
        for line in iter(stream.readline, ""):
            self._stderr_tail.append(line.rstrip("\r\n"))
            if len(self._stderr_tail) > 40:
                del self._stderr_tail[: len(self._stderr_tail) - 40]

    def _await_reply(self, expected_id: int) -> dict[str, Any]:
        deadline = time.monotonic() + self.command_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stderr_preview = "\n".join(self._stderr_tail[-10:])
                raise TimeoutError(
                    f"vbam-headless timed out waiting for id={expected_id}; stderr={stderr_preview}"
                )
            try:
                line = self._stdout_queue.get(timeout=min(0.25, remaining))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None:
                    stderr_preview = "\n".join(self._stderr_tail[-10:])
                    raise RuntimeError(
                        f"vbam-headless exited prematurely ({self._proc.returncode}): {stderr_preview}"
                    )
                continue

            if line is None:
                stderr_preview = "\n".join(self._stderr_tail[-10:])
                raise RuntimeError(f"vbam-headless closed stdout unexpectedly: {stderr_preview}")

            if not line.startswith("HEADLESS "):
                self._stderr_tail.append(line)
                if len(self._stderr_tail) > 40:
                    del self._stderr_tail[: len(self._stderr_tail) - 40]
                continue

            payload = json.loads(line[9:])
            if payload.get("id") != expected_id or payload.get("ok") is not True:
                raise RuntimeError(f"Invalid vbam-headless reply for id={expected_id}: {payload!r}")
            return payload

    def _send_command(self, verb: str, args: str) -> dict[str, Any]:
        if self._closed or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("VbamHeadlessEnv is not running")
        self._serial += 1
        cmd_id = self._serial
        self._proc.stdin.write(f"{verb} {cmd_id} {args}\n")
        self._proc.stdin.flush()
        return self._await_reply(expected_id=cmd_id)

    def capture(self, filename: str) -> Path:
        """Capture current GBA framebuffer into output_dir/filename without advancing frames."""
        safe_name = Path(filename).name
        reply = self._send_command("CAPTURE", safe_name)
        if int(reply["frames"]) != self._frame_count:
            raise RuntimeError(
                f"CAPTURE unexpectedly advanced frames: {self._frame_count} -> {reply['frames']}"
            )
        out_path = self.output_dir / safe_name
        # Allow brief DrvFs metadata sync if NTFS lags slightly behind stdout flush.
        deadline = time.monotonic() + 2.0
        while not out_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not out_path.is_file():
            raise FileNotFoundError(f"Captured frame missing on disk: {out_path}")
        return out_path

    def _send_step_chunk(self, mask: int, held: int, gap: int) -> dict[str, Any]:
        before = self._frame_count
        reply = self._send_command("STEP", f"{int(mask)} {int(held)} {int(gap)}")
        expected = before + int(held) + int(gap)
        if int(reply["frames"]) != expected:
            raise RuntimeError(f"Frame count mismatch: expected {expected}, got {reply['frames']}")
        self._frame_count = int(reply["frames"])
        return reply

    def _step_single_mask(self, mask: int, held: int, gap: int) -> dict[str, Any]:
        rem_held = int(held)
        rem_gap = int(gap)
        if rem_held <= MAX_HELD_FRAMES_PER_STEP and rem_gap <= MAX_GAP_FRAMES_PER_STEP:
            return self._send_step_chunk(mask, rem_held, rem_gap)

        last_reply: dict[str, Any] = {"frames": self._frame_count, "ok": True}
        while rem_held > 0:
            chunk = min(MAX_HELD_FRAMES_PER_STEP, rem_held)
            rem_held -= chunk
            # Only tail-attach a small gap onto the final hold chunk when it fits protocol limits.
            tail_gap = rem_gap if (rem_held == 0 and rem_gap <= MAX_GAP_FRAMES_PER_STEP) else 0
            rem_gap -= tail_gap
            last_reply = self._send_step_chunk(mask, chunk, tail_gap)
        while rem_gap > 0:
            chunk = min(MAX_GAP_FRAMES_PER_STEP, rem_gap)
            rem_gap -= chunk
            last_reply = self._send_step_chunk(0, 0, chunk)
        return last_reply

    def step(self, mask: int, held: int, gap: int) -> dict[str, Any]:
        """Advance emulator by holding `mask` for `held` frames then releasing for `gap` frames."""
        if held < 0 or gap < 0 or (held == 0 and gap == 0):
            raise ValueError(f"Invalid step frame counts held={held}, gap={gap}")

        held_int = int(held)
        gap_int = int(gap)
        if held_int == 0:
            return self._step_single_mask(0, 0, gap_int)

        bits = _split_single_bit_masks(mask)
        if len(bits) <= 1:
            return self._step_single_mask(bits[0] if bits else 0, held_int, gap_int)

        # Native vbam-headless C protocol (vbam-headless.cpp:109) rejects multi-bit masks;
        # serialize active bits sequentially while preserving exact held+gap frame totals.
        active_bits = bits[:held_int]
        base, rem = divmod(held_int, len(active_bits))
        last_reply: dict[str, Any] = {"frames": self._frame_count, "ok": True}
        for idx, bit in enumerate(active_bits):
            bit_held = base + (1 if idx < rem else 0)
            bit_gap = gap_int if idx == len(active_bits) - 1 else 0
            last_reply = self._step_single_mask(bit, bit_held, bit_gap)
        return last_reply

    def execute_steps(self, steps: Sequence[tuple[int, int, int]]) -> int:
        """Execute a sequence of (mask, held, gap) steps and return total frames advanced."""
        total = 0
        for mask, held, gap in steps:
            if held <= 0 and gap <= 0:
                continue
            self.step(mask, held, gap)
            total += int(held) + int(gap)
        return total

    def close(self) -> None:
        """Terminate headless emulator subprocess cleanly."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass

"""Channel 3b v2 (D1): Targeted Bilibili multi-P / time-section video harvester."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import httpx

from flywheel.config import FlywheelConfig, Genre, VALID_GENRES
from flywheel.db import utc_now_iso

ViewMode = Literal["pov", "tournament_ob"]

_BVID_RE = re.compile(r"\b(BV[0-9A-Za-z]{8,14})\b")
_PAGE_QUERY_RE = re.compile(r"[?&]p=(\d+)")
_TIME_PART_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2}(?:\.\d+)?)$|^(\d+(?:\.\d+)?)$")

# Default guardrail so multi-hour tournament broadcasts are never downloaded whole by accident.
DEFAULT_MAX_CLIP_DURATION_SEC = 900.0
DEFAULT_BILIBILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}


@dataclass(frozen=True)
class BilibiliPageInfo:
    """Resolved metadata for one page (分 P) of a Bilibili BV video."""

    page: int
    part_title: str
    duration_sec: float
    cid: int | None = None


@dataclass(frozen=True)
class HarvestedVideoProvenance:
    """Structured provenance manifest saved alongside every harvested video clip."""

    schema_version: str
    bvid: str
    page: int
    part_title: str
    video_title: str
    clip_range: str | None
    clip_start_sec: float | None
    clip_end_sec: float | None
    duration_sec: float | None
    source_url: str
    genre: str
    game_id: str
    view_mode: ViewMode
    mask_profile: str
    video_file: str
    manifest_file: str
    outcome_hint: str | None
    downloaded_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_bvid_and_page(url_or_bvid: str) -> tuple[str, int | None]:
    """Parse a Bilibili URL or bare BV ID into `(bvid, optional_page)`."""
    raw = str(url_or_bvid or "").strip()
    m = _BVID_RE.search(raw)
    if not m:
        raise ValueError(f"Cannot extract valid Bilibili BV id from: {url_or_bvid!r}")
    bvid = m.group(1)
    pm = _PAGE_QUERY_RE.search(raw)
    page = int(pm.group(1)) if pm and int(pm.group(1)) >= 1 else None
    return bvid, page


def parse_timestamp_seconds(ts: str) -> float:
    """Parse `HH:MM:SS`, `MM:SS`, or numeric seconds string into float seconds."""
    s = str(ts or "").strip()
    m = _TIME_PART_RE.match(s)
    if not m:
        raise ValueError(f"Invalid timestamp syntax: {ts!r}")
    if m.group(4) is not None:
        val = float(m.group(4))
        if val < 0:
            raise ValueError(f"Negative timestamp: {ts!r}")
        return val
    hrs = int(m.group(1) or 0)
    mins = int(m.group(2))
    secs = float(m.group(3))
    if mins >= 60 or secs >= 60:
        raise ValueError(f"Timestamp out of bounds: {ts!r}")
    return hrs * 3600.0 + mins * 60.0 + secs


def format_seconds_hms(seconds: float) -> str:
    """Format non-negative seconds as `HH:MM:SS`."""
    total = max(0, int(round(float(seconds))))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def normalize_clip_range(clip_range: str | None) -> tuple[str | None, float | None, float | None]:
    """Normalize a clip section string like `'00:02:00-00:03:30'` or `'120-210'`."""
    if not clip_range or not str(clip_range).strip():
        return None, None, None
    cleaned = str(clip_range).strip().lstrip("*").strip()
    if "-" not in cleaned:
        raise ValueError(f"clip_range must contain '-' separating start and end: {clip_range!r}")
    start_s, end_s = [part.strip() for part in cleaned.split("-", 1)]
    start_sec = parse_timestamp_seconds(start_s)
    end_sec = parse_timestamp_seconds(end_s)
    if end_sec <= start_sec:
        raise ValueError(f"clip_range end ({end_sec}s) must exceed start ({start_sec}s): {clip_range!r}")
    norm = f"{format_seconds_hms(start_sec)}-{format_seconds_hms(end_sec)}"
    return norm, start_sec, end_sec


def parse_pages_spec(pages: Sequence[int] | str | int | None, default_page: int = 1) -> list[int]:
    """Parse `--pages` specification (`1`, `'1,3'`, `'2-4'`, `[1, 2]`) into sorted unique 1-based page numbers."""
    if pages is None:
        return [max(1, int(default_page))]
    if isinstance(pages, int):
        if pages < 1:
            raise ValueError(f"Page number must be >= 1, got {pages}")
        return [pages]
    if isinstance(pages, str):
        result: list[int] = []
        for tok in pages.split(","):
            part = tok.strip()
            if not part:
                continue
            if "-" in part:
                a_s, b_s = part.split("-", 1)
                a, b = int(a_s.strip()), int(b_s.strip())
                if a < 1 or b < a:
                    raise ValueError(f"Invalid page range {part!r}")
                result.extend(range(a, b + 1))
            else:
                v = int(part)
                if v < 1:
                    raise ValueError(f"Invalid page index {v}")
                result.append(v)
        dedup = sorted(set(result))
        if not dedup:
            raise ValueError(f"Empty pages spec: {pages!r}")
        return dedup
    dedup = sorted({int(p) for p in pages})
    if not dedup or dedup[0] < 1:
        raise ValueError(f"Invalid pages sequence: {pages!r}")
    return dedup


def resolve_default_mask_profile(game_id: str, view_mode: ViewMode) -> str:
    """Resolve deterministic anti-leak mask profile from `game_id` and `view_mode`."""
    if view_mode != "tournament_ob":
        return "none"
    gid = str(game_id or "").strip().lower()
    if "hearthstone" in gid or gid in {"hs", "lushi"}:
        return "hearthstone_tournament_ob"
    return "generic_tournament_ob"


def fetch_bilibili_video_metadata(
    bvid: str,
    *,
    timeout_sec: float = 12.0,
) -> tuple[str, list[BilibiliPageInfo]]:
    """Fetch video title and page list metadata from Bilibili public API (no video download)."""
    video_title = bvid
    pages: list[BilibiliPageInfo] = []
    try:
        with httpx.Client(headers=DEFAULT_BILIBILI_HEADERS, timeout=timeout_sec, follow_redirects=True) as client:
            r_view = client.get(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
            if r_view.status_code == 200:
                vdata = r_view.json().get("data") or {}
                if isinstance(vdata, dict):
                    if vdata.get("title"):
                        video_title = str(vdata["title"]).strip()
                    raw_pages = vdata.get("pages") or []
                    for item in raw_pages:
                        if isinstance(item, dict):
                            pages.append(
                                BilibiliPageInfo(
                                    page=int(item.get("page") or len(pages) + 1),
                                    part_title=str(item.get("part") or "").strip(),
                                    duration_sec=float(item.get("duration") or 0.0),
                                    cid=int(item["cid"]) if item.get("cid") is not None else None,
                                )
                            )
            if not pages:
                r_pl = client.get(f"https://api.bilibili.com/x/player/pagelist?bvid={bvid}")
                if r_pl.status_code == 200:
                    for item in r_pl.json().get("data") or []:
                        if isinstance(item, dict):
                            pages.append(
                                BilibiliPageInfo(
                                    page=int(item.get("page") or len(pages) + 1),
                                    part_title=str(item.get("part") or "").strip(),
                                    duration_sec=float(item.get("duration") or 0.0),
                                    cid=int(item["cid"]) if item.get("cid") is not None else None,
                                )
                            )
    except Exception:  # noqa: BLE001
        pass
    return video_title, pages


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    return None


def _probe_duration_sec(video_path: Path) -> float | None:
    ffprobe = _find_binary("ffprobe")
    if ffprobe and video_path.is_file():
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return round(float(proc.stdout.strip()), 3)
        except Exception:  # noqa: BLE001
            pass
    return None


def build_yt_dlp_command(
    *,
    source_url: str,
    output_mp4: Path,
    clip_range: str | None = None,
    playlist_item: int | None = None,
    max_height: int = 720,
    yt_dlp_bin: str | None = None,
    ffmpeg_bin: str | None = None,
) -> list[str]:
    """Build deterministic `yt-dlp` command for targeted page / section download."""
    exe = yt_dlp_bin or _find_binary("yt-dlp") or "yt-dlp"
    ffm = ffmpeg_bin or _find_binary("ffmpeg")
    h = max(240, int(max_height))
    fmt = (
        f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={h}][ext=mp4]/"
        f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best"
    )
    cmd = [
        exe,
        "--no-warnings",
        "--newline",
        "--merge-output-format",
        "mp4",
        "-f",
        fmt,
        "-o",
        str(output_mp4),
    ]
    if ffm:
        cmd.extend(["--ffmpeg-location", str(Path(ffm).parent)])
    if playlist_item is not None and "?p=" not in source_url and "&p=" not in source_url:
        cmd.extend(["--playlist-items", str(int(playlist_item))])
    else:
        cmd.append("--no-playlist")
    if clip_range:
        cmd.extend(["--download-sections", f"*{clip_range}", "--force-keyframes-at-cuts"])
    cmd.append(source_url)
    return cmd


def load_video_provenance_manifest(video_path: Path) -> dict[str, Any] | None:
    """Load `<video_stem>.manifest.json` sidecar if present next to `video_path`."""
    candidates = [
        video_path.with_suffix(".manifest.json"),
        video_path.with_name(f"{video_path.stem}.manifest.json"),
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                continue
    return None


def harvest_bilibili_video(
    *,
    url_or_bvid: str,
    genre: Genre,
    game_id: str,
    cfg: FlywheelConfig,
    pages: Sequence[int] | str | int | None = None,
    clip_range: str | None = None,
    view_mode: ViewMode = "pov",
    mask_profile: str | None = None,
    outcome_hint: str | None = None,
    max_height: int = 720,
    max_clip_duration_sec: float = DEFAULT_MAX_CLIP_DURATION_SEC,
    allow_full_video: bool = False,
    overwrite: bool = False,
    timeout_sec: int = 300,
    yt_dlp_bin: str | None = None,
    ffmpeg_bin: str | None = None,
    runner: Any | None = None,
    metadata_fetcher: Any | None = None,
) -> dict[str, Any]:
    """Download targeted Bilibili page(s) and optional time section(s) into `inbox_videos/<genre>/<game_id>`."""
    if genre not in VALID_GENRES:
        raise ValueError(f"Unsupported genre {genre!r}; valid genres: {VALID_GENRES}")
    if view_mode not in ("pov", "tournament_ob"):
        raise ValueError(f"Unsupported view_mode {view_mode!r}; expected 'pov' or 'tournament_ob'")

    bvid, url_page = extract_bvid_and_page(url_or_bvid)
    norm_range, start_sec, end_sec = normalize_clip_range(clip_range)
    target_pages = parse_pages_spec(pages, default_page=url_page or 1)

    if norm_range is not None and start_sec is not None and end_sec is not None:
        clip_dur = end_sec - start_sec
        if not allow_full_video and clip_dur > float(max_clip_duration_sec):
            raise ValueError(
                f"Requested clip_range {norm_range} ({clip_dur:.1f}s) exceeds "
                f"max_clip_duration_sec={max_clip_duration_sec:.1f}s. Pass allow_full_video=True to override."
            )

    fetcher = metadata_fetcher or fetch_bilibili_video_metadata
    video_title, page_list = fetcher(bvid)
    page_map = {p.page: p for p in page_list}

    out_dir = cfg.inbox_videos_dir / genre / game_id
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_mask = mask_profile or resolve_default_mask_profile(game_id, view_mode)
    exec_fn = runner or subprocess.run

    items: list[dict[str, Any]] = []
    for page_num in target_pages:
        p_info = page_map.get(page_num)
        part_title = p_info.part_title if p_info else f"P{page_num}"
        full_dur = p_info.duration_sec if p_info else 0.0

        # Disk-safety guardrail: refuse blind multi-hour download when no clip_range was specified.
        if norm_range is None and not allow_full_video and full_dur > float(max_clip_duration_sec):
            raise ValueError(
                f"{bvid} p={page_num} ({part_title!r}) is {full_dur:.0f}s long (> {max_clip_duration_sec:.0f}s). "
                "Specify --section START-END (e.g. '00:05:00-00:06:30') to avoid filling disk, "
                "or pass allow_full_video=True explicitly."
            )

        range_slug = ""
        if norm_range:
            range_slug = "_" + norm_range.replace(":", "")
        stem = f"{bvid}_p{page_num:02d}{range_slug}"
        output_mp4 = out_dir / f"{stem}.mp4"
        manifest_path = out_dir / f"{stem}.manifest.json"
        source_url = f"https://www.bilibili.com/video/{bvid}/?p={page_num}"

        skipped_existing = False
        if output_mp4.is_file() and output_mp4.stat().st_size > 0 and not overwrite:
            skipped_existing = True
        else:
            if output_mp4.exists():
                output_mp4.unlink()
            cmd = build_yt_dlp_command(
                source_url=source_url,
                output_mp4=output_mp4,
                clip_range=norm_range,
                playlist_item=page_num,
                max_height=max_height,
                yt_dlp_bin=yt_dlp_bin,
                ffmpeg_bin=ffmpeg_bin,
            )
            proc = exec_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            rc = getattr(proc, "returncode", 0)
            if rc != 0:
                stderr_tail = str(getattr(proc, "stderr", "") or "")[-800:]
                stdout_tail = str(getattr(proc, "stdout", "") or "")[-400:]
                raise RuntimeError(
                    f"yt-dlp failed (rc={rc}) for {source_url}: {stderr_tail or stdout_tail}"
                )
            if not output_mp4.is_file() or output_mp4.stat().st_size == 0:
                raise RuntimeError(f"yt-dlp exited 0 but output file missing/empty: {output_mp4}")

        probed_dur = _probe_duration_sec(output_mp4)
        eff_dur = (
            probed_dur
            if probed_dur is not None
            else ((end_sec - start_sec) if (start_sec is not None and end_sec is not None) else (full_dur or None))
        )

        prov = HarvestedVideoProvenance(
            schema_version="channel3b.v2",
            bvid=bvid,
            page=page_num,
            part_title=part_title,
            video_title=video_title,
            clip_range=norm_range,
            clip_start_sec=start_sec,
            clip_end_sec=end_sec,
            duration_sec=eff_dur,
            source_url=source_url,
            genre=genre,
            game_id=game_id,
            view_mode=view_mode,
            mask_profile=resolved_mask,
            video_file=str(output_mp4.resolve()),
            manifest_file=str(manifest_path.resolve()),
            outcome_hint=outcome_hint,
            downloaded_at=utc_now_iso(),
        )
        manifest_path.write_text(json.dumps(prov.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        items.append({**prov.to_dict(), "skipped_existing": skipped_existing})

    return {
        "bvid": bvid,
        "video_title": video_title,
        "genre": genre,
        "game_id": game_id,
        "view_mode": view_mode,
        "mask_profile": resolved_mask,
        "out_dir": str(out_dir.resolve()),
        "clips_count": len(items),
        "clips": items,
    }

"""Configuration, paths, .env loading, and game profiles for the data flywheel."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Genre = Literal["pokemon", "rpg", "card", "avg", "strategy"]
SourceKind = Literal["lumine2", "human_rec", "airi_pokemon", "walkthrough_video"]

VALID_GENRES: tuple[Genre, ...] = ("pokemon", "rpg", "card", "avg", "strategy")
VALID_SOURCES: tuple[SourceKind, ...] = (
    "lumine2",
    "human_rec",
    "airi_pokemon",
    "walkthrough_video",
)

SERVICE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVICE_DIR.parent.parent
DEFAULT_CONFIG_DIR = SERVICE_DIR / "config"
DEFAULT_DATA_ROOT = REPO_ROOT / "tmp" / "game-data-flywheel"
DEFAULT_DASHBOARD_RUNS_ROOT = REPO_ROOT / "tmp" / "airi-vision-runs"

DEFAULT_NINFER_URL = "http://127.0.0.1:18080/v1/chat/completions"
DEFAULT_NINFER_MODEL = "qwen3.8-27b"
DEFAULT_MIMO_URL = "https://token-plan-cn.xiaomimimo.com/v1/chat/completions"
DEFAULT_MIMO_MODEL = "mimo-v2.6-pro"
DEFAULT_DINO_URL = "http://127.0.0.1:18081"
DEFAULT_STATUS_HOST = "127.0.0.1"
DEFAULT_STATUS_PORT = 18095


@dataclass(frozen=True)
class GameProfile:
    """Metadata and capture rules for a game in the flywheel."""

    game_id: str
    genre: Genre
    display_name: str
    control_mode: Literal["keyboard", "mouse", "hybrid"] = "hybrid"
    process_names: tuple[str, ...] = ()
    window_title_keywords: tuple[str, ...] = ()
    system_prompt_hint: str = ""
    key_map: dict[str, str] = field(default_factory=dict)


@dataclass
class FlywheelConfig:
    """Resolved runtime configuration for collectors, annotators, and exporters."""

    repo_root: Path = REPO_ROOT
    service_dir: Path = SERVICE_DIR
    config_dir: Path = DEFAULT_CONFIG_DIR
    data_root: Path = DEFAULT_DATA_ROOT
    dashboard_runs_root: Path = DEFAULT_DASHBOARD_RUNS_ROOT
    max_frame_side: int = 672
    jpeg_quality: int = 88
    ninfer_url: str = DEFAULT_NINFER_URL
    ninfer_model: str = DEFAULT_NINFER_MODEL
    mimo_url: str = DEFAULT_MIMO_URL
    mimo_model: str = DEFAULT_MIMO_MODEL
    dino_url: str = DEFAULT_DINO_URL
    status_host: str = DEFAULT_STATUS_HOST
    status_port: int = DEFAULT_STATUS_PORT

    @property
    def db_path(self) -> Path:
        return self.data_root / "flywheel.db"

    @property
    def raw_episodes_dir(self) -> Path:
        return self.data_root / "raw_episodes"

    @property
    def staging_dir(self) -> Path:
        return self.data_root / "staging"

    @property
    def inbox_videos_dir(self) -> Path:
        return self.data_root / "inbox_videos"

    @property
    def exports_dir(self) -> Path:
        return self.data_root / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.data_root / "logs"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_root,
            self.raw_episodes_dir,
            self.staging_dir,
            self.inbox_videos_dir,
            self.exports_dir,
            self.logs_dir,
            self.dashboard_runs_root,
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_repo_dotenv(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Parse key=value pairs from repo `.env` without modifying process env or logging secrets."""
    env_path = repo_root / ".env"
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    try:
        content = env_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return parsed
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def get_secret(names: tuple[str, ...], repo_root: Path = REPO_ROOT) -> str | None:
    """Resolve an API key or token from os.environ first, then `.env`."""
    for name in names:
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
    dotenv = load_repo_dotenv(repo_root)
    for name in names:
        val = dotenv.get(name)
        if val and val.strip():
            return val.strip()
    return None


def resolve_config(data_root: str | Path | None = None) -> FlywheelConfig:
    """Build FlywheelConfig honoring environment variables and optional CLI override."""
    env_data_root = os.environ.get("AIRI_FLYWHEEL_DATA_ROOT")
    resolved_data = (
        Path(data_root)
        if data_root is not None
        else Path(env_data_root) if env_data_root else DEFAULT_DATA_ROOT
    )
    config_dir = Path(os.environ.get("AIRI_FLYWHEEL_CONFIG_DIR") or DEFAULT_CONFIG_DIR)
    dashboard_root = Path(
        os.environ.get("AIRI_VISUAL_EVALUATION_ROOT") or DEFAULT_DASHBOARD_RUNS_ROOT
    )
    return FlywheelConfig(
        config_dir=config_dir,
        data_root=resolved_data.resolve(),
        dashboard_runs_root=dashboard_root.resolve(),
        ninfer_url=os.environ.get("AIRI_NINFER_URL") or DEFAULT_NINFER_URL,
        ninfer_model=os.environ.get("AIRI_NINFER_MODEL") or DEFAULT_NINFER_MODEL,
        mimo_url=os.environ.get("AIRI_MIMO_URL") or DEFAULT_MIMO_URL,
        mimo_model=os.environ.get("AIRI_MIMO_MODEL") or DEFAULT_MIMO_MODEL,
        dino_url=os.environ.get("AIRI_DINO_URL") or DEFAULT_DINO_URL,
    )


def load_whitelist_profiles(config_dir: Path = DEFAULT_CONFIG_DIR) -> list[GameProfile]:
    """Load game whitelist profiles from config/whitelist_games.json."""
    path = config_dir / "whitelist_games.json"
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    profiles: list[GameProfile] = []
    for item in raw.get("games", []):
        profiles.append(
            GameProfile(
                game_id=item["game_id"],
                genre=item["genre"],
                display_name=item.get("display_name", item["game_id"]),
                control_mode=item.get("control_mode", "hybrid"),
                process_names=tuple(p.lower() for p in item.get("process_names", [])),
                window_title_keywords=tuple(item.get("window_title_keywords", [])),
                system_prompt_hint=item.get("system_prompt_hint", ""),
                key_map=dict(item.get("key_map", {})),
            )
        )
    return profiles


def load_lumine2_catalog(config_dir: Path = DEFAULT_CONFIG_DIR) -> list[dict]:
    """Load curated Lumine2-data RPG/AVG subset metadata."""
    path = config_dir / "lumine2_catalog.json"
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return list(raw.get("games", []))

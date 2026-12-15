#!/usr/bin/env python3
"""Pure-Python Google Drive v3 REST client for Colab V4.5 VM sync & recovery.

Replaces `rclone` downloads and subprocess invocations inside Colab runtimes so
zero `downloads.rclone.org` fetches or `rclone` binaries/processes ever exist on
the GPU VM.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import configparser
import datetime
import fnmatch
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import requests

GOOGLE_DRIVE_REST_TOKEN = "__gdrive_rest__"
DRIVE_API_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_FILES_URL = "https://www.googleapis.com/upload/drive/v3/files"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
FOLDER_MIME = "application/vnd.google-apps.folder"
DEFAULT_CHUNK_SIZE = 64 * 1024 * 1024  # multiple of 256 KiB


def strip_remote_prefix(remote_spec: str) -> str:
    """Strip an optional `remote:` prefix while leaving bare or local paths untouched."""
    raw = str(remote_spec or "").strip()
    if not raw:
        return ""
    if ":" in raw and not raw.startswith("/") and not re.match(r"^[a-zA-Z]:[/\\]", raw):
        _, rest = raw.split(":", 1)
        return rest.strip("/")
    return raw.strip("/")


def _is_remote_spec(arg: str) -> bool:
    raw = str(arg or "").strip()
    if not raw or raw.startswith("/") or re.match(r"^[a-zA-Z]:[/\\]", raw):
        return False
    return ":" in raw


def extract_oauth_json_from_rclone_conf(
    conf_path: Path,
    remote_name: str = "gdrive_rw",
) -> dict[str, Any]:
    """Extract neutral Google OAuth2 credentials from an INI rclone.conf file."""
    if not conf_path.is_file():
        raise FileNotFoundError(f"Missing rclone.conf: {conf_path}")
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(conf_path, encoding="utf-8")

    section_name = remote_name if remote_name in cp else ""
    if not section_name:
        for sec in cp.sections():
            if str(cp[sec].get("type", "")).strip().lower() == "drive":
                section_name = sec
                break
    if not section_name:
        raise ValueError(f"No Google Drive section (e.g. [{remote_name}]) found in {conf_path}")

    sec = cp[section_name]
    token_raw = str(sec.get("token", "")).strip()
    if not token_raw:
        raise ValueError(f"Missing OAuth token JSON in section [{section_name}] of {conf_path}")
    tok = json.loads(token_raw)
    refresh_token = str(tok.get("refresh_token") or "").strip()
    if not refresh_token:
        raise ValueError(f"Missing refresh_token in section [{section_name}] of {conf_path}")

    return {
        "client_id": str(sec.get("client_id") or "").strip(),
        "client_secret": str(sec.get("client_secret") or "").strip(),
        "refresh_token": refresh_token,
        "access_token": str(tok.get("access_token") or "").strip(),
        "expiry": str(tok.get("expiry") or "").strip(),
        "token_uri": OAUTH_TOKEN_URL,
        "team_drive": str(sec.get("team_drive") or "").strip(),
    }


def _escape_drive_query_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_expiry(exp_str: str | None) -> datetime.datetime | None:
    raw = str(exp_str or "").strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)
    except Exception:
        return None


def _is_tmp_name(name: str) -> bool:
    return ".tmp" in name or name.endswith(".tmp")


class GDriveRestClient:
    """Thread-safe pure-Python Google Drive v3 REST API client."""

    def __init__(
        self,
        cred_source: Path | str | dict[str, Any],
        *,
        session: requests.Session | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        timeout: int = 180,
    ) -> None:
        if chunk_size <= 0 or chunk_size % (256 * 1024) != 0:
            raise ValueError("chunk_size must be a positive multiple of 256 KiB")
        if isinstance(cred_source, (Path, str)):
            creds = json.loads(Path(cred_source).read_text(encoding="utf-8"))
        elif isinstance(cred_source, dict):
            creds = dict(cred_source)
        else:
            raise TypeError(f"Unsupported cred_source type: {type(cred_source)!r}")

        self._client_id = str(creds.get("client_id") or "").strip()
        self._client_secret = str(creds.get("client_secret") or "").strip()
        self._refresh_token = str(creds.get("refresh_token") or "").strip()
        self._access_token = str(creds.get("access_token") or "").strip()
        self._expiry = _parse_expiry(creds.get("expiry"))
        self._token_uri = str(creds.get("token_uri") or OAUTH_TOKEN_URL).strip()
        self._team_drive = str(creds.get("team_drive") or "").strip()
        if not self._refresh_token and not self._access_token:
            raise ValueError("OAuth credentials require refresh_token or access_token")

        self._session = session or requests.Session()
        self._chunk_size = int(chunk_size)
        self._timeout = int(timeout)
        self._lock = threading.RLock()
        self._folder_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    def _get_access_token(self, *, force_refresh: bool = False) -> str:
        with self._lock:
            now = datetime.datetime.now(datetime.timezone.utc)
            if (
                not force_refresh
                and self._access_token
                and (self._expiry is None or now + datetime.timedelta(seconds=120) < self._expiry)
            ):
                return self._access_token

            if not self._refresh_token:
                if self._access_token:
                    return self._access_token
                raise RuntimeError("No refresh_token available to refresh Google OAuth access token")

            resp = self._session.post(
                self._token_uri,
                data={
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": self._refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=60,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Google OAuth refresh failed HTTP {resp.status_code}: {resp.text[:300]}")
            tok = resp.json()
            access_token = str(tok.get("access_token") or "").strip()
            if not access_token:
                raise RuntimeError("Google OAuth refresh response missing access_token")
            expires_in = int(tok.get("expires_in") or 3600)
            self._access_token = access_token
            self._expiry = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=expires_in)
            return self._access_token

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        retries: int = 5,
        allow_401_refresh: bool = True,
        **kwargs: Any,
    ) -> requests.Response:
        refreshed_on_401 = False
        last_exc: Exception | None = None
        for attempt in range(retries):
            token = self._get_access_token()
            req_headers = dict(headers or {})
            req_headers["Authorization"] = f"Bearer {token}"
            try:
                resp = self._session.request(
                    method,
                    url,
                    headers=req_headers,
                    timeout=kwargs.pop("timeout", self._timeout) if attempt == 0 and "timeout" in kwargs else self._timeout,
                    **kwargs,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)))
                    continue
                raise

            if resp.status_code == 401 and allow_401_refresh and not refreshed_on_401:
                refreshed_on_401 = True
                self._get_access_token(force_refresh=True)
                continue

            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(min(30.0, 1.5 * (2**attempt)))
                continue
            return resp

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Drive REST request failed after {retries} attempts: {method} {url}")

    def _root_id(self) -> str:
        return self._team_drive or "root"

    def _find_child(self, parent_id: str, name: str) -> dict[str, Any] | None:
        escaped = _escape_drive_query_value(name)
        q = f"'{parent_id}' in parents and name = '{escaped}' and trashed = false"
        params = {
            "q": q,
            "fields": "files(id,name,mimeType,size)",
            "pageSize": "10",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        resp = self._request_with_retry("GET", DRIVE_API_FILES_URL, params=params)
        if resp.status_code != 200:
            raise RuntimeError(f"Drive files.list failed HTTP {resp.status_code}: {resp.text[:300]}")
        files = list((resp.json() or {}).get("files") or [])
        if not files:
            return None
        for f in files:
            if f.get("mimeType") == FOLDER_MIME:
                return f
        return files[0]

    def resolve_path(self, remote_path: str) -> dict[str, Any] | None:
        cleaned = strip_remote_prefix(remote_path)
        parts = tuple(p for p in cleaned.split("/") if p)
        if not parts:
            return {"id": self._root_id(), "name": "", "mimeType": FOLDER_MIME, "size": "0"}

        parent_id = self._root_id()
        for idx, seg in enumerate(parts):
            prefix = parts[: idx + 1]
            with self._lock:
                cached = self._folder_cache.get(prefix)
            if cached is not None:
                cur = cached
            else:
                cur = self._find_child(parent_id, seg)
                if cur is None:
                    return None
                if cur.get("mimeType") == FOLDER_MIME:
                    with self._lock:
                        self._folder_cache[prefix] = cur
            parent_id = str(cur["id"])
            if idx == len(parts) - 1:
                return cur
        return None

    def ensure_folder(self, remote_path: str) -> str:
        cleaned = strip_remote_prefix(remote_path)
        parts = tuple(p for p in cleaned.split("/") if p)
        if not parts:
            return self._root_id()

        with self._lock:
            parent_id = self._root_id()
            for idx, seg in enumerate(parts):
                prefix = parts[: idx + 1]
                cached = self._folder_cache.get(prefix)
                if cached is not None:
                    parent_id = str(cached["id"])
                    continue
                found = self._find_child(parent_id, seg)
                if found is not None and found.get("mimeType") == FOLDER_MIME:
                    self._folder_cache[prefix] = found
                    parent_id = str(found["id"])
                    continue
                if found is not None and found.get("mimeType") != FOLDER_MIME:
                    raise RuntimeError(f"Path component {'/'.join(prefix)} exists as a file, not a folder")
                resp = self._request_with_retry(
                    "POST",
                    DRIVE_API_FILES_URL,
                    params={"supportsAllDrives": "true", "fields": "id,name,mimeType,size"},
                    json={"name": seg, "mimeType": FOLDER_MIME, "parents": [parent_id]},
                )
                if resp.status_code not in (200, 201):
                    raise RuntimeError(f"Drive folder create failed HTTP {resp.status_code}: {resp.text[:300]}")
                created = resp.json()
                self._folder_cache[prefix] = created
                parent_id = str(created["id"])
            return parent_id

    def _list_children(self, folder_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, str] = {
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,size)",
                "pageSize": "1000",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._request_with_retry("GET", DRIVE_API_FILES_URL, params=params)
            if resp.status_code != 200:
                raise RuntimeError(f"Drive list_children failed HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json() or {}
            out.extend(list(data.get("files") or []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return out

    def lsjson(self, remote_target: str, *, recursive: bool = False) -> list[dict[str, Any]] | None:
        target = self.resolve_path(remote_target)
        if target is None:
            return None
        if target.get("mimeType") != FOLDER_MIME:
            name = str(target.get("name") or Path(strip_remote_prefix(remote_target)).name)
            return [
                {
                    "Path": name,
                    "Name": name,
                    "Size": int(target.get("size") or 0),
                    "IsDir": False,
                    "ID": str(target.get("id") or ""),
                }
            ]

        rows: list[dict[str, Any]] = []

        def _walk(fid: str, prefix: str) -> None:
            for item in self._list_children(fid):
                name = str(item.get("name") or "")
                rel = f"{prefix}/{name}" if prefix else name
                is_dir = item.get("mimeType") == FOLDER_MIME
                rows.append(
                    {
                        "Path": rel,
                        "Name": name,
                        "Size": -1 if is_dir else int(item.get("size") or 0),
                        "IsDir": is_dir,
                        "ID": str(item.get("id") or ""),
                    }
                )
                if recursive and is_dir:
                    _walk(str(item["id"]), rel)

        _walk(str(target["id"]), "")
        return rows

    def read_bytes(self, remote_file: str) -> bytes | None:
        meta = self.resolve_path(remote_file)
        if meta is None or meta.get("mimeType") == FOLDER_MIME:
            return None
        resp = self._request_with_retry(
            "GET",
            f"{DRIVE_API_FILES_URL}/{meta['id']}",
            params={"alt": "media", "supportsAllDrives": "true"},
        )
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise RuntimeError(f"Drive read_bytes failed HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.content

    def read_json(self, remote_file: str) -> dict[str, Any] | None:
        raw = self.read_bytes(remote_file)
        if not raw:
            return None
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def download_file(
        self,
        remote_file: str,
        local_dst: Path,
        *,
        expected_size: int | None = None,
    ) -> Path:
        meta = self.resolve_path(remote_file)
        if meta is None or meta.get("mimeType") == FOLDER_MIME:
            raise FileNotFoundError(f"Remote Drive file not found: {remote_file}")
        file_id = str(meta["id"])
        remote_size = int(meta.get("size") or 0)
        target_size = int(expected_size) if expected_size is not None else remote_size

        local_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_dst.with_name(f".{local_dst.name}.tmp.{os.getpid()}")
        downloaded = 0
        url = f"{DRIVE_API_FILES_URL}/{file_id}"
        try:
            with tmp.open("wb") as fh:
                for attempt in range(6):
                    headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
                    token = self._get_access_token()
                    headers["Authorization"] = f"Bearer {token}"
                    try:
                        with self._session.get(
                            url,
                            params={"alt": "media", "supportsAllDrives": "true"},
                            headers=headers,
                            stream=True,
                            timeout=self._timeout,
                        ) as resp:
                            if resp.status_code == 401 and attempt == 0:
                                self._get_access_token(force_refresh=True)
                                continue
                            if resp.status_code in (429, 500, 502, 503, 504):
                                time.sleep(min(30.0, 2.0 * (2**attempt)))
                                continue
                            if resp.status_code == 416 and target_size > 0 and downloaded == target_size:
                                break
                            if resp.status_code not in (200, 206):
                                raise RuntimeError(
                                    f"Drive download HTTP {resp.status_code} for {remote_file}: {resp.text[:300]}"
                                )
                            if resp.status_code == 200 and downloaded > 0:
                                fh.seek(0)
                                fh.truncate(0)
                                downloaded = 0
                            for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                                if chunk:
                                    fh.write(chunk)
                                    downloaded += len(chunk)
                            break
                    except requests.RequestException as exc:
                        if attempt + 1 >= 6:
                            raise RuntimeError(f"Drive download stream failed for {remote_file}: {exc}") from exc
                        time.sleep(min(30.0, 2.0 * (2**attempt)))

            if target_size > 0 and downloaded != target_size:
                raise RuntimeError(
                    f"Drive download size mismatch for {remote_file}: got {downloaded} != expected {target_size}"
                )
            os.replace(tmp, local_dst)
            return local_dst
        finally:
            tmp.unlink(missing_ok=True)

    def _initiate_resumable_upload(
        self,
        *,
        name: str,
        parent_id: str,
        total_size: int,
        existing_file_id: str | None = None,
    ) -> str:
        if existing_file_id:
            url = f"{DRIVE_UPLOAD_FILES_URL}/{existing_file_id}"
            method = "PATCH"
            metadata: dict[str, Any] = {}
        else:
            url = DRIVE_UPLOAD_FILES_URL
            method = "POST"
            metadata = {"name": name, "parents": [parent_id]}

        headers = {
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(total_size),
        }
        resp = self._request_with_retry(
            method,
            url,
            params={"uploadType": "resumable", "supportsAllDrives": "true", "fields": "id,name,size"},
            headers=headers,
            json=metadata,
        )
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"Failed initiating resumable upload ({method} {name}): HTTP {resp.status_code} {resp.text[:300]}")
        location = resp.headers.get("Location") or resp.headers.get("location")
        if not location:
            raise RuntimeError("Drive resumable upload init response missing Location header")
        return location

    def _query_upload_offset(self, upload_uri: str, total_size: int) -> int | None:
        resp = self._request_with_retry(
            "PUT",
            upload_uri,
            headers={"Content-Range": f"bytes */{total_size}", "Content-Length": "0"},
            data=b"",
            retries=3,
        )
        if resp.status_code in (200, 201):
            return total_size
        if resp.status_code == 308:
            rng = resp.headers.get("Range") or resp.headers.get("range") or ""
            m = re.search(r"bytes=0-(\d+)", rng)
            return int(m.group(1)) + 1 if m else 0
        return None

    def upload_file(self, local_path: Path, remote_file: str) -> dict[str, Any]:
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file missing for Drive upload: {local_path}")
        cleaned = strip_remote_prefix(remote_file)
        parts = [p for p in cleaned.split("/") if p]
        if not parts:
            raise ValueError(f"Invalid remote_file target: {remote_file!r}")
        file_name = parts[-1]
        parent_remote = "/".join(parts[:-1])
        parent_id = self.ensure_folder(parent_remote)
        existing = self._find_child(parent_id, file_name)
        existing_id = str(existing["id"]) if existing and existing.get("mimeType") != FOLDER_MIME else None

        total_size = int(local_path.stat().st_size)
        upload_uri = self._initiate_resumable_upload(
            name=file_name,
            parent_id=parent_id,
            total_size=total_size,
            existing_file_id=existing_id,
        )

        if total_size == 0:
            resp = self._request_with_retry(
                "PUT",
                upload_uri,
                headers={"Content-Length": "0"},
                data=b"",
            )
            if resp.status_code not in (200, 201):
                raise RuntimeError(f"Drive 0-byte upload failed HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()

        offset = 0
        result_meta: dict[str, Any] | None = None
        with local_path.open("rb") as fh:
            for retry_cycle in range(8):
                while offset < total_size:
                    fh.seek(offset)
                    chunk = fh.read(self._chunk_size)
                    if not chunk:
                        break
                    end = offset + len(chunk) - 1
                    headers = {
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{total_size}",
                    }
                    try:
                        resp = self._request_with_retry(
                            "PUT",
                            upload_uri,
                            headers=headers,
                            data=chunk,
                            retries=3,
                        )
                    except requests.RequestException:
                        queried = self._query_upload_offset(upload_uri, total_size)
                        if queried is not None:
                            offset = queried
                            break
                        raise
                    if resp.status_code in (200, 201):
                        result_meta = resp.json()
                        offset = total_size
                        break
                    if resp.status_code == 308:
                        rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                        m = re.search(r"bytes=0-(\d+)", rng)
                        offset = int(m.group(1)) + 1 if m else end + 1
                        continue
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(30.0, 2.0 * (2**retry_cycle)))
                        queried = self._query_upload_offset(upload_uri, total_size)
                        if queried is not None:
                            offset = queried
                        break
                    raise RuntimeError(
                        f"Drive resumable chunk upload failed HTTP {resp.status_code} ({remote_file}): {resp.text[:300]}"
                    )
                if result_meta is not None or offset >= total_size:
                    break

        if result_meta is None:
            meta = self.resolve_path(remote_file)
            if meta is None:
                raise RuntimeError(f"Drive upload did not finalize file metadata for {remote_file}")
            result_meta = meta

        got_size = int(result_meta.get("size") or total_size)
        if got_size != total_size:
            raise RuntimeError(f"Drive uploaded size mismatch for {remote_file}: {got_size} != {total_size}")
        return result_meta

    def upload_directory(
        self,
        local_dir: Path,
        remote_dir: str,
        *,
        exclude_names: set[str] | None = None,
        exclude_patterns: Sequence[str] = (),
        max_workers: int = 3,
    ) -> None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Local directory missing for Drive upload: {local_dir}")
        base_remote = strip_remote_prefix(remote_dir)
        self.ensure_folder(base_remote)

        existing_items = self.lsjson(base_remote, recursive=True) or []
        remote_sizes: dict[str, int] = {
            str(it.get("Path") or ""): int(it.get("Size") or 0)
            for it in existing_items
            if not bool(it.get("IsDir"))
        }

        excluded = set(exclude_names or set())
        jobs: list[tuple[Path, str]] = []
        subfolders: set[str] = set()
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file():
                continue
            name = p.name
            if name in excluded or _is_tmp_name(name):
                continue
            rel = p.relative_to(local_dir).as_posix()
            if any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in exclude_patterns):
                continue
            local_sz = int(p.stat().st_size)
            if remote_sizes.get(rel) == local_sz:
                continue
            if "/" in rel:
                subfolders.add(f"{base_remote}/{rel.rsplit('/', 1)[0]}")
            jobs.append((p, f"{base_remote}/{rel}"))

        for sf in sorted(subfolders):
            self.ensure_folder(sf)

        if not jobs:
            return
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
            futs = [pool.submit(self.upload_file, lp, rf) for lp, rf in jobs]
            for fut in futs:
                fut.result()

    def download_directory(
        self,
        remote_dir: str,
        local_dir: Path,
        *,
        exclude_names: set[str] | None = None,
        exclude_patterns: Sequence[str] = (),
    ) -> None:
        base_remote = strip_remote_prefix(remote_dir)
        items = self.lsjson(base_remote, recursive=True)
        if items is None:
            raise FileNotFoundError(f"Remote Drive directory not found: {remote_dir}")
        local_dir.mkdir(parents=True, exist_ok=True)
        excluded = set(exclude_names or set())
        for it in items:
            if bool(it.get("IsDir")):
                continue
            rel = str(it.get("Path") or "").strip("/")
            name = str(it.get("Name") or Path(rel).name)
            if not rel or name in excluded or _is_tmp_name(name):
                continue
            if any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in exclude_patterns):
                continue
            dst = local_dir / rel
            exp_sz = int(it.get("Size") or 0)
            if dst.is_file() and exp_sz >= 0 and int(dst.stat().st_size) == exp_sz:
                continue
            self.download_file(f"{base_remote}/{rel}", dst, expected_size=exp_sz if exp_sz >= 0 else None)

    def delete_path(self, remote_path: str) -> bool:
        meta = self.resolve_path(remote_path)
        if meta is None:
            return False
        resp = self._request_with_retry(
            "DELETE",
            f"{DRIVE_API_FILES_URL}/{meta['id']}",
            params={"supportsAllDrives": "true"},
        )
        if resp.status_code not in (200, 204, 404):
            raise RuntimeError(f"Drive delete failed HTTP {resp.status_code}: {resp.text[:300]}")
        parts = tuple(p for p in strip_remote_prefix(remote_path).split("/") if p)
        with self._lock:
            for key in list(self._folder_cache.keys()):
                if len(key) >= len(parts) and key[: len(parts)] == parts:
                    del self._folder_cache[key]
        return resp.status_code != 404


def make_gdrive_rest_runner(
    client: GDriveRestClient,
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return an rclone-compatible `runner` backed purely by GDriveRestClient."""

    def _runner(cmd: Sequence[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        tokens = [str(c) for c in cmd]
        args = tokens[1:] if len(tokens) > 1 else []
        i = 0
        pos: list[str] = []
        recursive = False
        excludes: list[str] = []
        while i < len(args):
            tok = args[i]
            if tok == "--recursive":
                recursive = True
                i += 1
            elif tok == "--exclude" and i + 1 < len(args):
                excludes.append(args[i + 1])
                i += 2
            elif tok in ("--config", "--drive-chunk-size", "--transfers", "--tpslimit", "--retries", "--low-level-retries"):
                i += 2
            elif tok.startswith("-"):
                i += 1
            else:
                pos.append(tok)
                i += 1

        if not pos:
            return subprocess.CompletedProcess(tokens, 2, "", "Missing Drive action")

        action = pos[0]
        try:
            if action == "version":
                return subprocess.CompletedProcess(tokens, 0, "gdrive-rest-v3\n", "")
            if action == "mkdir" and len(pos) >= 2:
                client.ensure_folder(pos[1])
                return subprocess.CompletedProcess(tokens, 0, "", "")
            if action == "lsjson" and len(pos) >= 2:
                items = client.lsjson(pos[1], recursive=recursive)
                if items is None:
                    return subprocess.CompletedProcess(tokens, 3, "", f"not found: {pos[1]}")
                return subprocess.CompletedProcess(tokens, 0, json.dumps(items), "")
            if action == "cat" and len(pos) >= 2:
                raw = client.read_bytes(pos[1])
                if raw is None:
                    return subprocess.CompletedProcess(tokens, 3, "", f"not found: {pos[1]}")
                return subprocess.CompletedProcess(tokens, 0, raw.decode("utf-8", errors="replace"), "")
            if action == "copyto" and len(pos) >= 3:
                src, dst = pos[1], pos[2]
                if _is_remote_spec(src) and not _is_remote_spec(dst):
                    client.download_file(src, Path(dst))
                elif not _is_remote_spec(src) and _is_remote_spec(dst):
                    client.upload_file(Path(src), dst)
                else:
                    return subprocess.CompletedProcess(tokens, 2, "", f"Unsupported copyto endpoints: {src} -> {dst}")
                return subprocess.CompletedProcess(tokens, 0, "", "")
            if action == "copy" and len(pos) >= 3:
                src, dst = pos[1], pos[2]
                ex_names = {e for e in excludes if "*" not in e and "?" not in e}
                ex_pats = [e for e in excludes if "*" in e or "?" in e]
                if _is_remote_spec(src) and not _is_remote_spec(dst):
                    client.download_directory(src, Path(dst), exclude_names=ex_names, exclude_patterns=ex_pats)
                elif not _is_remote_spec(src) and _is_remote_spec(dst):
                    client.upload_directory(Path(src), dst, exclude_names=ex_names, exclude_patterns=ex_pats)
                else:
                    return subprocess.CompletedProcess(tokens, 2, "", f"Unsupported copy endpoints: {src} -> {dst}")
                return subprocess.CompletedProcess(tokens, 0, "", "")
            if action == "purge" and len(pos) >= 2:
                client.delete_path(pos[1])
                return subprocess.CompletedProcess(tokens, 0, "", "")
            return subprocess.CompletedProcess(tokens, 2, "", f"Unsupported Drive action: {action}")
        except Exception as exc:
            return subprocess.CompletedProcess(tokens, 1, "", f"{type(exc).__name__}: {exc}")

    return _runner

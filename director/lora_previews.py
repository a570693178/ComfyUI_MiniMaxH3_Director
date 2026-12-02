"""LoRA picker data for the MiniMax H3 Director: previews, trigger words, details.

Lora-Manager-style "persistent index + on-demand loading" for 100k+ LoRA
libraries. Previews are the sidecar files Lora-Manager/Civitai helpers keep
next to a LoRA (``<name>.preview.<ext>`` or ``<name>.<ext>``: png/jpg/jpeg/
webp/gif or mp4/webm), falling back to ``preview_url`` in LoRA Manager's
``<name>.metadata.json``.

Why not scan everything per request (the old approach): a full catalog used to
read every safetensors header -- tens of minutes across four HDDs, and the
result was lost on every restart. Instead:

1. **Persistent index** -- ``<user dir>/minimax_director_lora_index.json``
   caches per-LoRA info (preview, triggers, base model, title, tags) keyed by
   an mtime signature. Restarts load it in seconds.
2. **Cheap bulk build** -- one ``os.scandir`` walk per loras root collects
   lora files + sidecar previews + metadata mtimes in a single pass. The bulk
   build parses only ``.metadata.json`` sidecars (Lora-Manager writes those
   for managed libraries); safetensors headers are *never* read in bulk.
3. **On-demand fallback** -- trigger words for LoRAs without a metadata
   sidecar are read from the safetensors header lazily, one file at a time,
   via ``/minimax/director/lora_detail`` when the picker shows that LoRA.
4. **Progressive serving** -- ``/minimax/director/lora_previews`` publishes
   partial results (``building: true``) while the index builds; the frontend
   polls until ready, so previews appear as the scan advances.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import folder_paths
from aiohttp import web

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.lora_previews")

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
VIDEO_EXTS = (".mp4", ".webm")
_CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}
MAX_TRIGGERS = 12
MAX_TAGS = 6
_HEADER_LIMIT = 16 * 1024 * 1024
_KOHYA_DATASET = re.compile(r"^\d+_(.+)$")
_META_SUFFIX = ".metadata.json"
_META_SUFFIX_LEN = len(_META_SUFFIX)
_PREVIEW_SUFFIX = ".preview"
_REBUILD_TTL = 600.0  # seconds before a built index is refreshed in the background
_PUBLISH_EVERY = 2000
_WORKERS = 8

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_lock = threading.RLock()
_state: dict = {
    "entries": {},     # name -> entry dict (sig/p/pp/t/b/l/g/hdr)
    "paths": {},       # name -> absolute lora path
    "building": False,
    "ready": False,
    "progress": 0,
    "total": 0,
    "version": 0,
    "built_at": 0.0,
    "dirty": False,
}
_wire_cache: dict = {"key": None, "body": None}
_names_cache: dict = {"names": None, "ts": 0.0}
_NAMES_TTL = 60.0
_names_refreshing = threading.Lock()
_flush_started = False


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _inside_roots(path: str) -> bool:
    p = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    for root in folder_paths.get_folder_paths("loras"):
        r = os.path.normcase(os.path.normpath(os.path.abspath(root)))
        if p == r or p.startswith(r + os.sep):
            return True
    return False


def _kind(ext: str) -> str:
    return "video" if ext in VIDEO_EXTS else "image"


def _as_list(value) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [value] if value.strip() else []
    return value if isinstance(value, list) else []


def _read_manager_metadata(base: str) -> dict:
    """LoRA Manager's ``<name>.metadata.json``, or {}."""
    path = f"{base}{_META_SUFFIX}"
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_header_metadata(path: str) -> dict:
    """``__metadata__`` of a safetensors header, without reading any tensors."""
    try:
        with open(path, "rb") as fh:
            size = struct.unpack("<Q", fh.read(8))[0]
            if size <= 0 or size > _HEADER_LIMIT:
                return {}
            meta = json.loads(fh.read(size)).get("__metadata__")
    except (OSError, ValueError, struct.error, AttributeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _trigger_words_from_meta(manager: dict) -> list[str]:
    civitai = manager.get("civitai") if isinstance(manager.get("civitai"), dict) else {}
    raw = _as_list(civitai.get("trainedWords")) + _as_list(manager.get("trainedWords"))
    return _clean_words(raw)


def _trigger_words(manager: dict, header: dict) -> list[str]:
    civitai = manager.get("civitai") if isinstance(manager.get("civitai"), dict) else {}
    raw = _as_list(civitai.get("trainedWords")) + _as_list(manager.get("trainedWords"))
    phrase = header.get("modelspec.trigger_phrase")
    if phrase:
        raw.append(phrase)
    try:
        frequency = json.loads(header.get("ss_tag_frequency") or "{}")
    except (TypeError, ValueError):
        frequency = {}
    if isinstance(frequency, dict):
        for dataset in frequency:
            match = _KOHYA_DATASET.match(str(dataset))
            if match:
                raw.append(match.group(1))
    return _clean_words(raw)


def _clean_words(raw: list) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = " ".join(str(item).split())[:200]
        if text and text.lower() not in seen:
            seen.add(text.lower())
            words.append(text)
        if len(words) >= MAX_TRIGGERS:
            break
    return words


def full_lora_names() -> list[str]:
    """全部 LoRA 文件名的未截断列表。

    核心补丁把 get_filename_list() 截断到 LORA_LIST_CAP（20 条）以防 11 万
    LoRA 撑爆 object_info 白屏；本插件自己取列表必须走未截断的
    get_filename_list_()（返回 (列表, 目录信息, 耗时) 元组，取 [0]）。

    先走核心的 cached_filename_list_（object_info prewarm 之后基本总是命中，
    毫秒级）；未命中才全量扫盘（四盘 12 万+文件需数分钟）。
    """
    try:
        cached = folder_paths.cached_filename_list_("loras")
        if cached is not None:
            return cached[0]
    except Exception:
        pass
    return folder_paths.get_filename_list_("loras")[0]


# ---------------------------------------------------------------------------
# Disk scan: one pass per root collects loras + sidecars + mtimes
# ---------------------------------------------------------------------------
def _lora_extensions() -> set[str]:
    try:
        folders = folder_paths.folder_names_and_paths.get("loras")
        if folders and folders[1]:
            return {e.lower() for e in folders[1]}
    except Exception:
        pass
    try:
        return {e.lower() for e in folder_paths.supported_pt_extensions}
    except AttributeError:
        return {".safetensors", ".pt", ".bin", ".ckpt", ".gguf"}


def _scan_roots() -> dict[str, tuple]:
    """``{name: (path, lora_mtime, preview_tuple|None, meta_mtime)}``.

    ``name`` matches ComfyUI's own listing (``os.path.relpath``, os separators).
    ``preview_tuple`` is ``(ext, mtime, marker)`` -- marker True for
    ``<stem>.preview.<ext>`` sidecars, False for ``<stem>.<ext>``.
    """
    lora_exts = _lora_extensions()
    result: dict[str, tuple] = {}
    for root in folder_paths.get_folder_paths("loras"):
        root_abs = os.path.abspath(root)
        for dirpath, files in _scan_dir(root_abs):
            rel_dir = os.path.relpath(dirpath, root_abs)
            for stem, rec in files.items():
                if not rec.get("path"):
                    continue
                filename = stem + rec["ext"]
                name = filename if rel_dir == "." else os.path.join(rel_dir, filename)
                if name in result:
                    continue
                preview = _pick_preview(rec)
                result[name] = (rec["path"], rec["m"], preview, rec.get("meta", 0.0))
    return result


def _scan_dir(root: str):
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        files: dict[str, dict] = {}
        dirs = []
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=True):
                    if e.name != ".git":
                        dirs.append(e.path)
                    continue
                if not e.is_file():
                    continue
                name = e.name
                if name.endswith(_META_SUFFIX):
                    files.setdefault(name[:-_META_SUFFIX_LEN], {})["meta"] = e.stat(follow_symlinks=True).st_mtime
                    continue
                stem, ext = os.path.splitext(name)
                ext = ext.lower()
                if not stem:
                    continue
                rec = files.setdefault(stem, {})
                if ext in _scan_exts():
                    if not rec.get("path"):
                        st = e.stat(follow_symlinks=True)
                        rec["m"] = st.st_mtime
                        rec["path"] = e.path
                        rec["ext"] = ext
                elif ext in IMAGE_EXTS or ext in VIDEO_EXTS:
                    m = e.stat(follow_symlinks=True).st_mtime
                    if stem.endswith(_PREVIEW_SUFFIX):
                        files.setdefault(stem[: -len(_PREVIEW_SUFFIX)], {}).setdefault("prevm", {})[ext] = m
                    else:
                        rec.setdefault("prev", {})[ext] = m
            except OSError:
                continue
        stack.extend(dirs)
        if files:
            yield d, files


_LORA_EXTS_SCAN: set[str] | None = None


def _scan_exts() -> set[str]:
    """Lora file extensions, resolved lazily (extra paths register late)."""
    global _LORA_EXTS_SCAN
    if _LORA_EXTS_SCAN is None:
        _LORA_EXTS_SCAN = _lora_extensions()
    return _LORA_EXTS_SCAN


def _pick_preview(rec: dict) -> tuple | None:
    prev = rec.get("prev") or {}
    prev_marker = rec.get("prevm") or {}
    for ext in IMAGE_EXTS + VIDEO_EXTS:
        m = prev_marker.get(ext)
        if m is not None:
            return (ext, m, True)
        m = prev.get(ext)
        if m is not None:
            return (ext, m, False)
    return None


def _sibling_preview(lora_path: str, want_kind: str | None = None):
    """Direct sidecar lookup next to a LoRA (used before the index is ready)."""
    base = os.path.splitext(lora_path)[0]
    stem = os.path.basename(base)
    try:
        names = os.listdir(os.path.dirname(lora_path))
    except OSError:
        return None
    for ext in IMAGE_EXTS + VIDEO_EXTS:
        if want_kind and _kind(ext) != want_kind:
            continue
        for cand in (f"{stem}{_PREVIEW_SUFFIX}{ext}", f"{stem}{ext}"):
            full = os.path.join(os.path.dirname(lora_path), cand)
            if os.path.isfile(full):
                return full
    return None


# ---------------------------------------------------------------------------
# Persistent index
# ---------------------------------------------------------------------------
def _index_path() -> str:
    return os.path.join(folder_paths.get_user_directory(), "minimax_director_lora_index.json")


def _raw_entry(entry: dict) -> list:
    p = entry.get("p")
    return [
        entry["sig"][0],
        entry["sig"][1],
        entry["sig"][2],
        (0 if p[0] == "image" else 1) if p else -1,
        p[1] if p else 0,
        entry["t"] or 0,
        entry["b"] or 0,
        entry["l"] or 0,
        entry["g"] or 0,
        1 if entry.get("hdr") else 0,
    ]


def _from_raw(raw: list) -> dict | None:
    try:
        sig = [float(raw[0]), float(raw[1]), float(raw[2])]
        code = raw[3]
        p = ("image" if code == 0 else "video", float(raw[4])) if code in (0, 1) else None
        return {
            "sig": sig,
            "p": p,
            "pp": None,
            "t": list(raw[5]) if isinstance(raw[5], list) else [],
            "b": raw[6] or None,
            "l": raw[7] or None,
            "g": list(raw[8]) if isinstance(raw[8], list) else [],
            "hdr": bool(raw[9]) if len(raw) > 9 else True,
        }
    except (IndexError, TypeError, ValueError):
        return None


def _load_index() -> dict[str, list]:
    path = _index_path()
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    entries = data.get("entries") if isinstance(data, dict) else None
    return entries if isinstance(entries, dict) else {}


def _dump_index() -> None:
    with _lock:
        if not _state["dirty"]:
            return
        raw = {name: _raw_entry(e) for name, e in _state["entries"].items()}
        _state["dirty"] = False
    path = _index_path()
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"v": 2, "entries": raw}, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
        log.info("Director LoRA index persisted: %d entries", len(raw))
    except OSError as exc:
        log.warning("Director LoRA index persist failed: %s", exc)
        with _lock:
            _state["dirty"] = True


def _flush_loop() -> None:
    while True:
        time.sleep(120)
        try:
            if _state["dirty"] and not _state["building"]:
                _dump_index()
        except Exception as exc:
            log.debug("Director LoRA index flush error: %s", exc)


# ---------------------------------------------------------------------------
# Index build (background thread)
# ---------------------------------------------------------------------------
def _entry_from_row(path: str, lora_m: float, preview: tuple | None, meta_m: float) -> dict:
    meta = _read_manager_metadata(os.path.splitext(path)[0]) if meta_m else {}
    p = None
    pp = None
    prev_m = 0.0
    if preview:
        ext, pm, marker = preview
        prev_m = float(pm)
        p = (_kind(ext), int(pm))
        pp = os.path.splitext(path)[0] + (_PREVIEW_SUFFIX if marker else "") + ext
    else:
        url = str(meta.get("preview_url") or "")
        if url.lower().endswith(IMAGE_EXTS + VIDEO_EXTS) and os.path.isfile(url) and _inside_roots(url):
            p = (_kind(os.path.splitext(url)[1].lower()), int(_mtime(url)))
            pp = os.path.normpath(url)

    civitai = meta.get("civitai") if isinstance(meta.get("civitai"), dict) else {}
    base_model = str(meta.get("base_model") or "").strip()
    if base_model.lower() in ("", "unknown"):
        base_model = str(civitai.get("baseModel") or "").strip()
    title = str((civitai.get("model") or {}).get("name") or meta.get("model_name") or "").strip()
    if title.lower() == os.path.basename(os.path.splitext(path)[0]).lower():
        title = ""
    return {
        "sig": [lora_m, meta_m, prev_m],
        "p": p,
        "pp": pp,
        "t": _trigger_words_from_meta(meta),
        "b": base_model or None,
        "l": title or None,
        "g": [str(t).strip() for t in _as_list(meta.get("tags")) if str(t).strip()][:MAX_TAGS],
        "hdr": bool(meta_m),
    }


def _build_worker(item: tuple):
    name, row = item
    path, lora_m, preview, meta_m = row
    try:
        return name, _entry_from_row(path, lora_m, preview, meta_m), path
    except Exception as exc:
        log.debug("LoRA info failed for %s: %s", name, exc)
        return name, None, path


def _sig_match(cached_sig: list, lora_m: float, meta_m: float, prev_m: float) -> bool:
    """Change detection with 1s tolerance: older index versions truncated the
    preview mtime to int, and exact float comparison would re-parse the whole
    library on every restart."""
    try:
        return (
            abs(cached_sig[0] - lora_m) <= 1.0
            and abs(cached_sig[1] - meta_m) <= 1.0
            and abs(cached_sig[2] - prev_m) <= 1.0
        )
    except (IndexError, TypeError):
        return False


def _publish(progress: int, total: int, bump: bool) -> None:
    with _lock:
        _state["progress"] = progress
        _state["total"] = total
        if bump:
            _state["version"] += 1


def _build_index_thread() -> None:
    with _lock:
        if _state["building"]:
            return
        _state["building"] = True
        _state["ready"] = False
    try:
        started = time.monotonic()
        rows = _scan_roots()
        name_set = set(full_lora_names())
        if name_set:
            rows = {n: r for n, r in rows.items() if n in name_set}
        total = len(rows)
        old = _load_index()

        jobs: list[tuple] = []
        with _lock:
            _state["paths"] = {}
            keep = set()
            for name, row in rows.items():
                path = row[0]
                _state["paths"][name] = path
                keep.add(name)
                raw = old.get(name)
                cached = _from_raw(raw) if raw else None
                prev_m = row[2][1] if row[2] else 0.0
                if cached and _sig_match(cached["sig"], row[1], row[3], prev_m):
                    _state["entries"][name] = cached
                else:
                    _state["entries"].pop(name, None)
                    jobs.append((name, row))
            for name in [n for n in list(_state["entries"]) if n not in keep]:
                del _state["entries"][name]
            _state["version"] += 1
            _state["progress"] = 0
            _state["total"] = total
        log.info(
            "Director LoRA index build: %d loras (%d cached, %d to parse)",
            total, total - len(jobs), len(jobs),
        )

        done = 0
        with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
            for name, entry, path in pool.map(_build_worker, jobs):
                with _lock:
                    if entry:
                        _state["entries"][name] = entry
                    else:
                        _state["entries"].pop(name, None)
                done += 1
                if done % _PUBLISH_EVERY == 0:
                    _publish(done, total, True)
                if done % 20000 == 0:
                    with _lock:
                        _state["dirty"] = True
                    _dump_index()

        with _lock:
            _state["ready"] = True
            _state["dirty"] = True
            _state["version"] += 1
        _dump_index()
        log.info(
            "Director LoRA index built in %.1fs: %d entries",
            time.monotonic() - started, total,
        )
    except Exception:
        log.exception("Director LoRA index build failed")
    finally:
        with _lock:
            _state["building"] = False
            _state["built_at"] = time.monotonic()


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------
def _has_data(entry: dict) -> bool:
    return bool(entry.get("p") or entry.get("t") or entry.get("b") or entry.get("l") or entry.get("g"))


def _wire_entry(entry: dict) -> list:
    p = entry.get("p")
    return [
        [0 if p[0] == "image" else 1, p[1]] if p else 0,
        entry["t"] or 0,
        entry["b"] or 0,
        entry["l"] or 0,
        entry["g"] or 0,
    ]


def _catalog_body() -> str:
    building = _state["building"]
    key = (_state["version"], building)
    if _wire_cache["key"] == key and _wire_cache["body"]:
        return _wire_cache["body"]
    with _lock:
        catalog = {
            name: _wire_entry(e)
            for name, e in _state["entries"].items()
            if _has_data(e)
        }
        body = json.dumps(
            {
                "catalog": catalog,
                "building": building,
                "ready": _state["ready"],
                "progress": _state["progress"],
                "total": _state["total"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    _wire_cache["key"] = key
    _wire_cache["body"] = body
    return body


def _catalog_response() -> web.Response:
    """Catalog as gzip (cached per version): the full catalog for a 125k LoRA
    library is ~45MB of JSON -- 6MB or so compressed, one compress per change."""
    body = _catalog_body()
    key = (_state["version"], _state["building"])
    if _wire_cache.get("gzkey") != key:
        _wire_cache["gzkey"] = key
        _wire_cache["gz"] = gzip.compress(body.encode("utf-8"), compresslevel=3)
    return web.Response(
        body=_wire_cache["gz"],
        content_type="application/json",
        headers={"Content-Encoding": "gzip"},
    )


async def minimax_lora_previews(request):
    try:
        with _lock:
            idle = not _state["building"]
            ready = _state["ready"]
            stale = idle and ready and (time.monotonic() - _state["built_at"]) > _REBUILD_TTL
        if idle and (not ready or stale):
            # 启动预热未跑/失败，或索引过期：后台重建（stale-while-revalidate）。
            _start_bg(_build_index_thread)
        return _catalog_response()
    except Exception as exc:
        log.warning("MiniMax H3 Director LoRA catalog failed: %s", exc)
        return web.json_response({"catalog": {}, "building": False, "error": str(exc)}, status=500)


def _refresh_names_locked() -> None:
    if _names_refreshing.locked():
        return
    with _names_refreshing:
        if _names_cache["names"] is not None and (time.monotonic() - _names_cache["ts"]) <= _NAMES_TTL:
            return
        names = full_lora_names()
        _names_cache["names"] = names
        _names_cache["ts"] = time.monotonic()
        log.info("Director LoRA names refreshed: %d entries", len(names))


def _start_bg(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="mmx-lora-refresh").start()


def prewarm_lora_caches() -> None:
    """启动预热：后台线程刷新 names 并构建/加载持久索引（不阻塞事件循环）。"""
    global _flush_started
    with _lock:
        if not _flush_started:
            _flush_started = True
            _start_bg(_flush_loop)

    def _run():
        try:
            _refresh_names_locked()
        except Exception as exc:
            log.warning("Director LoRA names prewarm failed: %s", exc)
        try:
            _build_index_thread()
        except Exception as exc:
            log.warning("Director LoRA index prewarm failed: %s", exc)

    _start_bg(_run)


async def minimax_lora_names(request):
    """提供全量 LoRA 文件名列表，供前端 loraNames() 使用。

    前端原从 /object_info/LoraLoader 取 combo 列表，但核心补丁会截断该列表，
    导致 Director 的 LoRA 选择器只见几十个文件；本路由返回未截断全量。
    重活走 to_thread（12 万+文件首扫需数分钟，绝不能阻塞事件循环）。
    """
    try:
        cached_hit = folder_paths.cached_filename_list_("loras") is not None
        stale = _names_cache["names"] is None or (time.monotonic() - _names_cache["ts"]) > _NAMES_TTL
        if stale:
            if cached_hit:
                await asyncio.to_thread(_refresh_names_locked)
            elif _names_cache["names"] is None:
                # 无任何缓存（首扫需数分钟）：后台预热 + 返回空（前端走 fallback）。
                _start_bg(_refresh_names_locked)
                return web.json_response({"names": [], "building": True})
            else:
                # 有旧快照：立即返回 stale，后台刷新（绝不阻塞请求）。
                _start_bg(_refresh_names_locked)
        return web.json_response({"names": _names_cache["names"] or []})
    except Exception as exc:
        log.warning("MiniMax H3 Director LoRA list failed: %s", exc)
        return web.json_response({"names": [], "error": str(exc)}, status=500)


def _preview_file_sync(name: str) -> str | None:
    name = str(name or "")
    with _lock:
        entry = _state["entries"].get(name)
        path = _state["paths"].get(name)
    if path and os.path.isfile(path):
        if entry and entry.get("pp") and os.path.isfile(entry["pp"]):
            return entry["pp"]
        # 索引未就绪或 pp 失效：直接看 lora 同目录的 sidecar。
        return _sibling_preview(path)
    return None


async def minimax_lora_preview(request):
    try:
        path = await asyncio.to_thread(_preview_file_sync, request.query.get("name", ""))
    except Exception:
        path = None
    if not path:
        return web.Response(status=404)
    ext = os.path.splitext(path)[1].lower()
    return web.FileResponse(
        path,
        headers={
            "Content-Type": _CONTENT_TYPES.get(ext, "application/octet-stream"),
            "Cache-Control": "max-age=86400",
        },
    )


def _detail_sync(name: str) -> list | None:
    name = str(name or "")
    with _lock:
        entry = _state["entries"].get(name)
        path = _state["paths"].get(name)
    if entry is None or path is None or not os.path.isfile(path):
        return None
    if not entry["t"] and not entry.get("hdr"):
        # 按需加载：没有 Lora-Manager metadata.json 的 LoRA 才读 safetensors 头。
        words = _trigger_words({}, _read_header_metadata(path))
        with _lock:
            entry["t"] = words
            entry["hdr"] = True
            _state["version"] += 1
            _state["dirty"] = True
    return _wire_entry(entry)


async def minimax_lora_detail(request):
    """单个 LoRA 的详情（触发词等），header 解析按需进行并回写持久索引。"""
    try:
        res = await asyncio.to_thread(_detail_sync, request.query.get("name", ""))
        if res is None:
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response({"entry": res})
    except Exception as exc:
        log.warning("MiniMax H3 Director LoRA detail failed: %s", exc)
        return web.json_response({"error": str(exc)}, status=500)

from __future__ import annotations

import ctypes
import os
import re
import stat
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

from data_contracts import ObsidianNote, ObsidianResult


MAX_FILE_BYTES = 65536
MAX_FILES = 100
MAX_NOTES = 4
MAX_EXCERPT = 1500


def _configured_directory() -> Path:
    allowed_value = os.environ.get("OBSIDIAN_ALLOWED_DIR", "").strip()
    if not allowed_value or not os.path.isabs(allowed_value):
        raise ValueError("OBSIDIAN_ALLOWED_DIR doit désigner un dossier autorisé absolu.")
    allowed = os.path.abspath(allowed_value)
    configured_value = os.environ.get("OBSIDIAN_NEWS_DIR", "").strip()
    if configured_value and not os.path.isabs(configured_value):
        raise ValueError("OBSIDIAN_NEWS_DIR doit désigner un dossier absolu.")
    configured = os.path.abspath(configured_value or allowed)
    if os.path.commonpath([os.path.normcase(allowed), os.path.normcase(configured)]) != os.path.normcase(allowed):
        raise ValueError("Le dossier configuré sort du périmètre autorisé.")
    return Path(configured)


def _is_reparse(metadata: os.stat_result) -> bool:
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _check_path_components(path: Path) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if _is_reparse(current.lstat()):
            raise ValueError("Les liens et points de réanalyse sont interdits.")


def _windows_directory_entries(directory: Path) -> list[str]:
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileInformationByHandleEx.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL
    kernel.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
    ]
    kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateFileW(str(directory), 0x81, 7, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attrs = (wintypes.DWORD * 2)()
        if not kernel.GetFileInformationByHandleEx(handle, 9, attrs, ctypes.sizeof(attrs)):
            raise ctypes.WinError(ctypes.get_last_error())
        if attrs[0] & 0x400:
            raise ValueError("Le dossier est un point de réanalyse.")
        name_buffer = ctypes.create_unicode_buffer(32768)
        length = kernel.GetFinalPathNameByHandleW(handle, name_buffer, len(name_buffer), 0)
        if not length or length >= len(name_buffer):
            raise ctypes.WinError(ctypes.get_last_error())
        actual = name_buffer.value.removeprefix("\\\\?\\")
        if os.path.normcase(os.path.abspath(actual)) != os.path.normcase(os.path.abspath(directory)):
            raise ValueError("Le dossier résolu diffère du dossier autorisé.")

        class DirectoryEntry(ctypes.Structure):
            _fields_ = [
                ("next_offset", wintypes.DWORD), ("index", wintypes.DWORD),
                ("times_and_sizes", ctypes.c_longlong * 6), ("attributes", wintypes.DWORD),
                ("name_length", wintypes.DWORD), ("ea_size", wintypes.DWORD),
                ("short_length", ctypes.c_ubyte), ("short_name", wintypes.WCHAR * 12),
                ("file_id", ctypes.c_longlong), ("name", wintypes.WCHAR * 1),
            ]

        buffer = ctypes.create_string_buffer(65536)
        names = []
        info_class = 11
        while kernel.GetFileInformationByHandleEx(handle, info_class, buffer, len(buffer)):
            info_class = 10
            offset = 0
            while True:
                entry = DirectoryEntry.from_buffer(buffer, offset)
                name = ctypes.wstring_at(
                    ctypes.addressof(buffer) + offset + DirectoryEntry.name.offset,
                    entry.name_length // ctypes.sizeof(wintypes.WCHAR),
                )
                if entry.attributes & 0x400 and name.lower().endswith(".md"):
                    raise ValueError("Un fichier Markdown est un point de réanalyse.")
                if name not in (".", "..") and not entry.attributes & (0x10 | 0x400):
                    names.append(name)
                if not entry.next_offset:
                    break
                offset += entry.next_offset
        error = ctypes.get_last_error()
        if error != 18:
            raise ctypes.WinError(error)
        return names
    finally:
        kernel.CloseHandle(handle)


def _read_windows_file(path: Path) -> bytes:
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileInformationByHandleEx.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL
    kernel.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
    ]
    kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    kernel.GetFileInformationByHandle.restype = wintypes.BOOL
    handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attrs = (wintypes.DWORD * 2)()
        if not kernel.GetFileInformationByHandleEx(handle, 9, attrs, ctypes.sizeof(attrs)):
            raise ctypes.WinError(ctypes.get_last_error())
        if attrs[0] & (0x10 | 0x400):
            raise ValueError("Le fichier est un lien ou un dossier.")
        class FileInformation(ctypes.Structure):
            _fields_ = [
                ("attributes", wintypes.DWORD), ("creation", wintypes.FILETIME),
                ("access", wintypes.FILETIME), ("write", wintypes.FILETIME),
                ("volume", wintypes.DWORD), ("size_high", wintypes.DWORD),
                ("size_low", wintypes.DWORD), ("links", wintypes.DWORD),
                ("index_high", wintypes.DWORD), ("index_low", wintypes.DWORD),
            ]
        information = FileInformation()
        if not kernel.GetFileInformationByHandle(handle, ctypes.byref(information)):
            raise ctypes.WinError(ctypes.get_last_error())
        if information.links != 1:
            raise ValueError("Les fichiers avec plusieurs liens physiques sont interdits.")
        buf = ctypes.create_unicode_buffer(32768)
        length = kernel.GetFinalPathNameByHandleW(handle, buf, len(buf), 0)
        if not length or length >= len(buf):
            raise ctypes.WinError(ctypes.get_last_error())
        actual = buf.value.removeprefix("\\\\?\\")
        if os.path.normcase(os.path.abspath(actual)) != os.path.normcase(os.path.abspath(path)):
            raise ValueError("Le fichier résolu diffère du chemin autorisé.")
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None
        with os.fdopen(fd, "rb") as stream:
            return stream.read(MAX_FILE_BYTES + 1)
    finally:
        if handle is not None:
            kernel.CloseHandle(handle)


def _parse_note(name: str, raw: bytes) -> ObsidianNote:
    text = raw.decode("utf-8-sig")
    frontmatter: dict = {}
    body = text
    if text.startswith("---\n") or text.startswith("---\r\n"):
        parts = re.split(r"^---\s*$", text, maxsplit=2, flags=re.MULTILINE)
        if len(parts) != 3:
            raise ValueError("Frontmatter YAML non terminé.")
        frontmatter = yaml.safe_load(parts[1]) or {}
        if not isinstance(frontmatter, dict):
            raise ValueError("Le frontmatter doit être un objet YAML.")
        body = parts[2].strip()
    value = frontmatter.get("date")
    if isinstance(value, datetime):
        note_date = value.date()
    elif isinstance(value, date):
        note_date = value
    elif value is not None:
        note_date = date.fromisoformat(str(value)[:10])
    else:
        match = re.match(r"^(\d{4}-\d{2}-\d{2})", name)
        if not match:
            raise ValueError("Date de note indisponible.")
        note_date = date.fromisoformat(match.group(1))
    tags = frontmatter.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("Les tags doivent être une liste de chaînes.")
    title = frontmatter.get("title", Path(name).stem)
    if not isinstance(title, str):
        raise ValueError("Le titre doit être une chaîne.")
    return ObsidianNote(
        filename=name, title=title[:300], date=note_date, tags=[tag[:100] for tag in tags[:20]],
        excerpt=body[:MAX_EXCERPT],
    )


def collect_obsidian_notes(
    ticker: str, company: str, *, max_age_days: int | None = None, now: datetime | None = None,
) -> ObsidianResult:
    collected_at = now or datetime.now(timezone.utc)
    if collected_at.tzinfo is None or collected_at.utcoffset() is None:
        raise ValueError("La date de collecte doit être UTC.")
    collected_at = collected_at.astimezone(timezone.utc)
    files_omitted = 0
    oversized_files: list[str] = []
    try:
        if max_age_days is None:
            max_age_days = int(os.environ.get("OBSIDIAN_MAX_AGE_DAYS", "14"))
        if max_age_days < 0:
            raise ValueError("La fenêtre de fraîcheur doit être positive.")
        directory = _configured_directory()
        try:
            _check_path_components(directory)
            if os.name != "nt":
                raise OSError("La lecture confinée est disponible uniquement sous Windows.")
            names = _windows_directory_entries(directory)
        except FileNotFoundError:
            return ObsidianResult(status="missing", fetched_at=collected_at)
        names = sorted(
            (name for name in names if name.lower().endswith(".md") and Path(name).name == name),
            key=lambda name: (
                bool(re.match(r"^\d{4}-\d{2}-\d{2}", name)),
                name[:10], name.casefold(),
            ),
            reverse=True,
        )
        files_omitted = max(0, len(names) - MAX_FILES)
        notes = []
        for name in names[:MAX_FILES]:
            raw = _read_windows_file(directory / name)
            if len(raw) > MAX_FILE_BYTES:
                files_omitted += 1
                oversized_files.append(name)
                continue
            note = _parse_note(name, raw)
            if collected_at.date() - timedelta(days=max_age_days) <= note.date <= collected_at.date():
                notes.append(note)
        terms = [term.casefold().strip() for term in (ticker, company) if len(term.strip()) >= 2]
        def rank(note: ObsidianNote) -> tuple:
            content = f"{note.title} {note.excerpt}".casefold()
            match = any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", content) for term in terms)
            macro = any(tag.casefold() in {"briefing", "economie", "économie", "synthese", "synthèse"} for tag in note.tags)
            return (-int(match), -int(macro), -note.date.toordinal(), note.filename.casefold())
        selected = sorted(
            (note for note in notes if rank(note)[:2] != (0, 0)),
            key=rank,
        )[:MAX_NOTES]
        return ObsidianResult(
            status="success" if selected else "empty",
            fetched_at=collected_at, notes=selected, files_omitted=files_omitted,
            oversized_files=oversized_files,
        )
    except (OSError, ValueError, OverflowError, RecursionError, UnicodeError, yaml.YAMLError) as error:
        return ObsidianResult(
            status="error", fetched_at=collected_at, error=str(error),
            files_omitted=files_omitted, oversized_files=oversized_files,
        )

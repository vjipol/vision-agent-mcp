#!/usr/bin/env python3
"""Восстановление внешних зависимостей: веса модели и рантайм llama-server.

Модель (~3 ГБ) и бинарники llama.cpp (~660 МБ) не хранятся в git — они крупнее
предела GitHub на файл. Вместо них в репозитории лежит deps/manifest.json с
прямыми ссылками, размерами и SHA-256, а этот скрипт восстанавливает файлы по
ним и проверяет целостность.

Скрипт использует только стандартную библиотеку: его нужно запустить ДО
setup.bat, когда сторонних пакетов ещё нет.

    py -3 -X utf8 scripts/fetch_deps.py            # модель + рантайм
    py -3 -X utf8 scripts/fetch_deps.py --model    # только модель
    py -3 -X utf8 scripts/fetch_deps.py --runtime cuda
    py -3 -X utf8 scripts/fetch_deps.py --verify   # ничего не качать, только проверить
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "deps" / "manifest.json"

_CHUNK = 1024 * 1024


def _human(size: float) -> str:
    """Размер в человекочитаемом виде."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GiB"


def _sha256(path: Path) -> str:
    """SHA-256 файла, чанками — файлы бывают на несколько гигабайт."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK * 8), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    """Прочитать deps/manifest.json."""
    if not MANIFEST_PATH.exists():
        raise SystemExit(
            f"Манифест не найден: {MANIFEST_PATH}\n"
            "Без него нечем проверять целостность — восстановите файл из репозитория."
        )
    with open(MANIFEST_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _download(url: str, dest: Path, expected_sha: str) -> None:
    """Скачать файл во временный путь и перенести на место только после проверки.

    Скачивание идёт в .part рядом с целью: прерванная загрузка не выглядит
    готовым файлом и не переживёт перезапуск.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    print(f"  → {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "vision-agent-mcp/fetch_deps"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            last_pct = -5
            with open(part, "wb") as handle:
                while True:
                    block = response.read(_CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    done += len(block)
                    if total:
                        pct = done * 100 // total
                        # Печатаем раз в 5%: на 3 ГБ это ~150 строк вместо 3000
                        if pct >= last_pct + 5:
                            print(f"    {pct:3d}%  ({_human(done)} / {_human(total)})", end="\r", flush=True)
                            last_pct = pct
    except urllib.error.HTTPError as exc:
        part.unlink(missing_ok=True)
        raise SystemExit(f"Ошибка загрузки {url}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        part.unlink(missing_ok=True)
        raise SystemExit(f"Ошибка загрузки {url}: {exc.reason}") from exc

    if total and done != total:
        part.unlink(missing_ok=True)
        raise SystemExit(f"Загрузка оборвалась: {_human(done)} из {_human(total)}")

    print(f"    100%  ({_human(done)} / {_human(total)})          ")
    actual = _sha256(part)
    if actual != expected_sha:
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"SHA-256 не совпал для {url}\n"
            f"  ожидалось: {expected_sha}\n"
            f"  получено : {actual}\n"
            "Файл удалён. Проверьте сеть или целостность манифеста."
        )
    shutil.move(str(part), str(dest))


def _extract(zip_path: Path, dest_dir: Path) -> None:
    """Распаковать архив в dest_dir с защитой от выхода за его пределы."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest_root / member.filename).resolve()
            # Защита от zip-slip: путь внутри архива не должен вылезать наружу
            if not str(target).startswith(str(dest_root)):
                raise SystemExit(f"Некорректный путь в архиве: {member.filename}")
        archive.extractall(dest_root)


def _verify(entry: dict, root: Path) -> bool:
    """Проверить наличие, размер и SHA-256 одного файла."""
    path = root / entry["dest"]
    if not path.exists():
        print(f"  ОТСУТСТВУЕТ  {entry['dest']}")
        return False
    size = path.stat().st_size
    if size != entry["size"]:
        print(f"  РАЗМЕР {entry['dest']}: {_human(size)}, ожидалось {_human(entry['size'])}")
        return False
    actual = _sha256(path)
    if actual != entry["sha256"]:
        print(f"  ХЕШ {entry['dest']}: не совпал ({actual[:12]}… != {entry['sha256'][:12]}…)")
        return False
    print(f"  ok          {entry['dest']}  ({_human(size)})")
    return True


def do_model(manifest: dict, verify_only: bool, force: bool) -> bool:
    """Скачать или проверить файлы модели."""
    model = manifest["model"]
    print(f"\nМодель: {model['repo']} (лицензия {model['license']})")
    ok = True
    for entry in model["files"]:
        path = PROJECT_ROOT / entry["dest"]
        if not force and path.exists() and path.stat().st_size == entry["size"]:
            if verify_only:
                ok &= _verify(entry, PROJECT_ROOT)
                continue
            print(f"  уже есть    {entry['name']}  ({_human(entry['size'])})")
            continue
        if verify_only:
            ok &= _verify(entry, PROJECT_ROOT)
            continue
        print(f"  скачиваю    {entry['name']}  ({_human(entry['size'])})")
        _download(entry["url"], path, entry["sha256"])
    return ok


def do_runtime(manifest: dict, variant: str, verify_only: bool, force: bool) -> bool:
    """Скачать или проверить рантайм llama-server."""
    runtime = manifest["runtime"]
    variants = runtime["variants"]
    if variant not in variants:
        raise SystemExit(
            f"Неизвестный вариант '{variant}'. Доступны: {', '.join(variants)}"
        )

    spec = variants[variant]
    dest_dir = PROJECT_ROOT / runtime["dest"]
    binary = dest_dir / "llama-server.exe"

    print(f"\nРантайм: llama.cpp {runtime['build']}, {spec['label']} (лицензия {runtime['license']})")
    print(f"  {spec['notes']}")

    if not verify_only and binary.exists() and not force:
        print(f"  уже есть    {runtime['dest']}\\llama-server.exe")
        return True

    if verify_only:
        if binary.exists():
            print(f"  ok          {runtime['dest']}\\llama-server.exe")
            return True
        print(f"  ОТСУТСТВУЕТ  {runtime['dest']}\\llama-server.exe")
        return False

    with tempfile.TemporaryDirectory(prefix="vam-fetch-") as tmp:
        for archive_spec in spec["archives"]:
            archive_path = Path(tmp) / archive_spec["name"]
            print(f"  скачиваю    {archive_spec['name']}  ({_human(archive_spec['size'])})")
            _download(archive_spec["url"], archive_path, archive_spec["sha256"])
            print("  распаковываю")
            _extract(archive_path, dest_dir)
            archive_path.unlink()

    if not binary.exists():
        raise SystemExit(f"После распаковки не найден {binary}")

    print(f"  готово      {runtime['dest']}\\llama-server.exe")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Скачать и проверить веса модели и рантайм llama.cpp.",
    )
    parser.add_argument("--model", action="store_true", help="только модель")
    parser.add_argument(
        "--runtime",
        nargs="?",
        const="cuda",
        choices=sorted(load_manifest()["runtime"]["variants"]),
        help="только рантайм (по умолчанию cuda)",
    )
    parser.add_argument("--verify", action="store_true", help="только проверить, ничего не качать")
    parser.add_argument("--force", action="store_true", help="перекачать даже если файл уже есть")
    args = parser.parse_args()

    manifest = load_manifest()

    want_model = args.model or not args.runtime
    want_runtime = args.runtime is not None or not (args.model or args.runtime)

    print("vision-agent-mcp — внешние зависимости")
    print(f"корень проекта: {PROJECT_ROOT}")
    if args.verify:
        print("режим: только проверка, ничего не скачивается")

    ok = True
    if want_model:
        ok &= do_model(manifest, args.verify, args.force)
    if want_runtime:
        ok &= do_runtime(manifest, args.runtime or "cuda", args.verify, args.force)

    print()
    if args.verify:
        print("Проверка завершена: " + ("всё на месте." if ok else "чего-то не хватает."))
    else:
        print("Готово. Дальше: setup.bat")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
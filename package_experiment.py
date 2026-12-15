"""Create one portable ZIP containing code, data, results and verified hashes."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import zipfile


WORKSPACE = Path(__file__).resolve().parent
ARCHIVE_ROOT = "神经网络实验三"
EXCLUDED_DIRS = {".venv", ".cache", ".git", "__pycache__", ".pytest_cache"}


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    archive_path = WORKSPACE / "神经网络实验三_完整实验包.zip"
    if archive_path.exists():
        raise FileExistsError(f"Archive already exists: {archive_path}")
    sources = []
    # Explicitly include task artifacts; do not traverse personal runtime/config directories.
    for child in sorted(WORKSPACE.iterdir(), key=lambda p: p.name):
        if child.is_file() and child.suffix.lower() in {".py", ".md", ".txt"}:
            sources.append((child, child.name))
        elif child.is_dir() and (child.name in {"data", "figures"} or child.name.startswith("results")):
            for path in sorted(child.rglob("*"), key=lambda p: str(p)):
                if (path.is_file() and not any(part in EXCLUDED_DIRS for part in path.relative_to(WORKSPACE).parts)
                        and path.suffix.lower() not in {".pyc", ".zip"}):
                    sources.append((path, path.relative_to(WORKSPACE).as_posix()))
    original_requirements = Path("F:/学科/大三/神经网络/实验三.docx")
    if not original_requirements.is_file():
        raise FileNotFoundError(original_requirements)
    sources.append((original_requirements, "实验要求/实验三.docx"))
    names = [name for _, name in sources]
    assert len(names) == len(set(names))
    required = ["开始阅读.md", "README.md", "model.py", "improved_model.py",
                "data/waimai_10k.csv", "figures/改进模块原理图.png", "figures/改进模块原理图.svg",
                "results_final_test/metrics.json", "results_final_ls01/summary.json",
                "results_improvement_study/selected_model/improved_model.pt"]
    assert all(name in names for name in required)
    files = []
    print(f"PACKING {len(sources)} source files", flush=True)
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=5, allowZip64=True) as archive:
        for index, (source, relative) in enumerate(sources, start=1):
            files.append({"path": relative, "size": source.stat().st_size, "sha256": digest_file(source)})
            archive.write(source, f"{ARCHIVE_ROOT}/{relative}")
            if index % 150 == 0 or index == len(sources):
                print(f"Packed {index}/{len(sources)} files", flush=True)
        manifest = {
            "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "archive_root": ARCHIVE_ROOT, "source_file_count": len(files),
            "uncompressed_source_bytes": sum(row["size"] for row in files),
            "exclusions": sorted(EXCLUDED_DIRS),
            "model_result_scope": "Original full model has the independent test score; improved M is validation-only",
            "files": files,
        }
        archive.writestr(f"{ARCHIVE_ROOT}/文件校验清单.json",
                         json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    print("VERIFYING archive contents and SHA-256 for every file", flush=True)
    with zipfile.ZipFile(archive_path, "r") as archive:
        assert len(archive.infolist()) == len(files) + 1
        for row in files:
            name = f"{ARCHIVE_ROOT}/{row['path']}"
            digest = hashlib.sha256()
            count = 0
            with archive.open(name) as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                    count += len(chunk)
            assert count == row["size"] and digest.hexdigest() == row["sha256"], name
        listed = archive.namelist()
        assert all(not any(part in EXCLUDED_DIRS for part in Path(name).parts) for name in listed)
        stored_manifest = json.loads(archive.read(f"{ARCHIVE_ROOT}/文件校验清单.json"))
        assert stored_manifest == manifest
    print(json.dumps({
        "archive": str(archive_path), "file_count": len(files) + 1,
        "size_bytes": archive_path.stat().st_size,
        "size_mib": round(archive_path.stat().st_size / 1024**2, 2),
        "sha256": digest_file(archive_path), "verified_all_file_hashes": True,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

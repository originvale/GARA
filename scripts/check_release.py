#!/usr/bin/env python
"""Check that the source release contains no experiment files or weights."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {".gitattributes", ".gitignore", "CITATION.cff", "LICENSE", "README.md",
             "SECURITY.md", "pyproject.toml", "requirements-lock.txt"}
FIGURES = {"docs/assets/gara_architecture.png", "docs/assets/gara_architecture.pdf"}
SUFFIXES = {"src": {".py"}, "tests": {".py"}, "scripts": {".py"},
            "docs": {".md"}, "configs": {".yaml"}}


def allowed(name):
    path = Path(name)
    if name in TOP_FILES or name in FIGURES or name == ".github/workflows/verify.yml":
        return True
    return path.parts[0] in SUFFIXES and path.suffix in SUFFIXES[path.parts[0]]


def release_files():
    if (ROOT/".git").exists():
        result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                cwd=ROOT, capture_output=True, check=True)
        return sorted({name for name in result.stdout.decode().split("\0") if name and (ROOT/name).is_file()})
    return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
                  and not any(part.endswith(".egg-info") for part in p.parts))


def main():
    names = release_files()
    blocked = [name for name in names if not allowed(name)]
    private_paths = []
    import re
    for name in names:
        if Path(name).suffix in {".py", ".md", ".toml", ".yaml", ".yml", ".cff"}:
            content = (ROOT/name).read_text(encoding="utf-8")
            if re.search(r"[A-Z]:[/\\](?:Projects|Users)[/\\]", content):
                private_paths.append(name)
    if blocked or private_paths:
        raise SystemExit(f"Release check failed: unexpected files={blocked}, private paths={private_paths}")
    print(f"PASS: {len(names)} source, configuration, documentation, and architecture files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

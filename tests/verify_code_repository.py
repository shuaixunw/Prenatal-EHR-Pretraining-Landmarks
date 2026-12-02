"""Verify code-only repository integrity: compilation, data-free policy, path hygiene, and synthetic smoke test."""

import py_compile
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_NON_PY = {
    ".gitignore",
    "LICENSE",
    "README.md",
    "requirements.txt",
    "external_validation_kit/README.md",
    "external_validation_kit/requirements.txt",
    "external_validation_kit/feature_catalog.csv",
    "external_validation_kit/site_mapping_template.csv",
    "external_validation_kit/manifest_example.json",
}

FORBIDDEN_PATTERNS = [
    ("Windows drive path", re.compile(r"\b[A-Za-z]:\\[\\\w\u4e00-\u9fff]")),
    ("Windows slash path", re.compile(r"(?<![a-zA-Z0-9])[A-Za-z]:/[\w\u4e00-\u9fff]")),
    ("Personal/cloud path", re.compile(r"shanx|OneDrive|产科数据|归档_2026|/content/drive|MyDrive", re.I)),
    ("Credential/token", re.compile(r"gho_|ghp_|AIza|client_secret", re.I)),
]


def main() -> None:
    all_files = [
        p for p in sorted(REPO_ROOT.rglob("*"))
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    py_files = [p for p in all_files if p.suffix == ".py"]
    non_py = [p.relative_to(REPO_ROOT).as_posix() for p in all_files if p.suffix != ".py"]

    unexpected = set(non_py) - ALLOWED_NON_PY
    assert not unexpected, f"Unexpected non-code/data files present: {sorted(unexpected)}"

    # 1. Syntax & bytecode compilation check across every Python module
    for py in py_files:
        py_compile.compile(str(py), doraise=True)

    # 2. Path & secret hygiene scan across all tracked files
    self_path = Path(__file__).resolve()
    for f in all_files:
        if f.resolve() == self_path:
            continue
        text = f.read_text(encoding="utf-8")
        for label, pat in FORBIDDEN_PATTERNS:
            match = pat.search(text)
            assert match is None, f"{label} leak in {f.relative_to(REPO_ROOT)}: {match.group(0)}"

    print(f"Compiled {len(py_files)} Python modules and verified {len(all_files)} repository files (0 data/path leaks).")

    # 3. Run standalone synthetic smoke test if torch is installed in current interpreter
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch not installed in current interpreter; skipping runtime smoke_test.py.")
        return

    res = subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / "external_validation_kit" / "smoke_test.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())


if __name__ == "__main__":
    main()

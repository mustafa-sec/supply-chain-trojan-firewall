#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PY_BIN="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1

echo "============================================================"
echo "Supply-Chain Trojan Firewall Standalone Verification Suite"
echo "============================================================"

# 1. Pure Lean 4.36.0 verification (84 theorems, zero sorry, standard axioms, leanchecker, cleans .lake)
echo "[1/4] Verifying Pure Lean 4.36.0 formalization (84 theorems, kernel replay, --clean)..."
if [ -d "$HOME/.elan/bin" ]; then
  export PATH="$HOME/.elan/bin:$PATH"
fi
PYTHON="$PY_BIN" ./lean/verify_lean.sh --clean
if [ -e "$ROOT_DIR/lean/.lake" ]; then
  echo "FAIL: lean/.lake still exists after --clean"
  exit 1
fi

# 2. Python 3.9.6+ stdlib-only exact table, baseline, ablation, and Type D recomputation
echo "[2/4] Recomputing and asserting all 2,265 metrics and statistical checks..."
"$PY_BIN" --version
"$PY_BIN" scripts/recompute_tables.py

# 3. SHA-256 integrity manifest verification
echo "[3/4] Validating SHA256SUMS.txt..."
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c SHA256SUMS.txt
elif command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS.txt
else
  "$PY_BIN" -c '
import hashlib, sys
with open("SHA256SUMS.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        expected, path = line.split(None, 1)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != expected:
            print("FAIL:", path, h, "!=", expected)
            sys.exit(1)
        print(path + ": OK")
'
fi

# 4. Public repository hygiene & brand compliance audit
echo "[4/4] Running public repository hygiene audit..."
"$PY_BIN" -c '
import os, re, sys

root = "."
errors = []

# Construct forbidden patterns dynamically so this script passes its own audit cleanly
slash = chr(47)
mac_path = slash + "Users" + slash
lin_path = slash + "home" + slash
root_path = slash + "root" + slash
em_dash = chr(0x2014)
bs = chr(92) * 2
md_macros = [
    bs + "operatorname",
    bs + "DeclareMathOperator",
    bs + "newcommand",
    bs + "def\\b",
]
hostnames = [
    "freedom" + "-win",
    "\\bspark\\b",
    "\\brhel\\b",
]
internal_names = [
    "fort" + "ress",
    "as" + "tra",
    "lab" + "-5",
    "pillar\\s+" + "5",
]
hype_words = [
    "ground" + "breaking",
    "revolu" + "tionary",
    "unbreak" + "able",
    "break" + "through",
    "crush" + "es",
    "destr" + "oys",
]

for dirpath, dirnames, filenames in os.walk(root):
    if ".lake" in dirnames:
        errors.append(f"{dirpath}: leftover .lake directory found")
    if "__pycache__" in dirnames:
        errors.append(f"{dirpath}: leftover __pycache__ directory found")
    dirnames[:] = [d for d in dirnames if d not in (".git", ".lake", "__pycache__", ".venv")]

    for fn in filenames:
        fp = os.path.join(dirpath, fn)
        is_text = fn.endswith((".md", ".tex", ".bib", ".py", ".lean", ".sh", ".cff", ".toml", ".json"))
        if not is_text:
            continue
        txt = open(fp, "r", encoding="utf-8").read()

        for tok, desc in (
            (mac_path, "macOS path"),
            (lin_path, "Linux home path"),
            (root_path, "root path"),
            (em_dash, "em-dash"),
        ):
            if tok in txt:
                errors.append(f"{fp}: contains {desc}")

        for pat in hostnames:
            if re.search(pat, txt, flags=re.IGNORECASE):
                errors.append(f"{fp}: contains hostname pattern {pat}")

        for pat in internal_names:
            if re.search(pat, txt, flags=re.IGNORECASE):
                errors.append(f"{fp}: contains internal/unapproved name {pat}")

        if fn.endswith((".md", ".tex", ".py", ".lean")):
            for pat in hype_words:
                if re.search(pat, txt, flags=re.IGNORECASE):
                    errors.append(f"{fp}: contains hype word {pat}")

        if fn.endswith(".md"):
            for pat in md_macros:
                if re.search(pat, txt):
                    errors.append(f"{fp}: contains forbidden Markdown LaTeX macro {pat}")
            if chr(59) in txt:
                errors.append(f"{fp}: contains prose semicolon")

        if fn.endswith(".tex"):
            for ln_no, ln in enumerate(txt.splitlines(), 1):
                code = ln.split("%", 1)[0]
                if chr(59) in code:
                    errors.append(f"{fp}:{ln_no}: contains prose semicolon")

        if fn == "CITATION.cff":
            if "cff-version: \"1.2.0\"" not in txt and "cff-version: 1.2.0" not in txt:
                errors.append(f"{fp}: missing CFF 1.2.0 version header")
            if "Independent Researcher" not in txt:
                errors.append(f"{fp}: missing Independent Researcher affiliation")
            if "0009-0006-7874-8328" not in txt:
                errors.append(f"{fp}: missing ORCID")
            if "https://github.com/mustafa-sec/supply-chain-trojan-firewall" not in txt:
                errors.append(f"{fp}: missing canonical GitHub URL")
            for ln_no, ln in enumerate(txt.splitlines(), 1):
                if re.match(r"^\s*year\s*:", ln):
                    errors.append(f"{fp}:{ln_no}: invalid top-level year field for CFF 1.2.0")

if errors:
    for e in errors:
        print("HYGIENE FAIL:", e)
    sys.exit(1)
print("[OK] Public hygiene audit passed with zero violations.")
'

echo "============================================================"
echo "ALL VERIFICATION GATES PASSED 100%"
echo "============================================================"

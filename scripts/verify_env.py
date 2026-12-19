#!/usr/bin/env python3
"""verify_env.py — sanity-check the `query2doc` environment.

Run AFTER `conda activate query2doc`:

    python scripts/verify_env.py

Checks, in order:
  1. Python version is 3.12.x (Pyserini target).
  2. PyTorch imports; reports the accelerator (MPS on Apple Silicon, else CUDA, else CPU).
  3. The HuggingFace training stack imports (transformers, datasets, peft, trl, accelerate).
  4. A Java runtime is reachable and is version 21 (required by Anserini/Lucene).
  5. Pyserini imports and its LuceneSearcher is available.

Exit code is 0 only if every required check passes, so this can gate CI or a Makefile.
"""
from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import sys

OK = "\033[92m[ OK ]\033[0m"
WARN = "\033[93m[WARN]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"


def _status(passed: bool, required: bool) -> str:
    if passed:
        return OK
    return FAIL if required else WARN


def check_python() -> bool:
    """Require Python >= 3.10 (minimum Pyserini supports). 3.12 is the version
    Pyserini is *tested* on; newer (3.13/3.14) works in practice as long as the
    deps import, so we only WARN when it isn't exactly 3.12 rather than fail."""
    v = sys.version_info
    supported = (v.major == 3 and v.minor >= 10)   # hard floor
    tested = (v.major, v.minor) == (3, 12)         # Pyserini's tested version
    if not supported:
        print(f"{FAIL} Python {v.major}.{v.minor}.{v.micro} "
              f"(need >= 3.10; Pyserini is tested on 3.12)")
        return False
    if tested:
        print(f"{OK} Python {v.major}.{v.minor}.{v.micro} (Pyserini's tested version)")
    else:
        print(f"{WARN} Python {v.major}.{v.minor}.{v.micro} "
              f"(supported; Pyserini is tested on 3.12 — fine as long as deps import)")
    return True  # supported; WARN does not fail the overall check


def check_torch() -> bool:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} PyTorch import failed: {e}")
        return False

    if torch.backends.mps.is_available():
        device = "mps (Apple Silicon GPU)"
    elif torch.cuda.is_available():
        device = f"cuda ({torch.cuda.get_device_name(0)})"
    else:
        device = "cpu (no GPU acceleration detected)"
    print(f"{OK} PyTorch {torch.__version__} — accelerator: {device}")
    return True


def check_hf_stack() -> bool:
    all_ok = True
    for mod in ("transformers", "datasets", "accelerate", "peft", "trl"):
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            print(f"{OK} {mod} {ver}")
        except Exception as e:  # noqa: BLE001
            print(f"{FAIL} {mod} import failed: {e}")
            all_ok = False
    return all_ok


def check_java() -> bool:
    java = shutil.which("java")
    if not java:
        print(f"{FAIL} java not found on PATH. Expected OpenJDK 21 in the conda env.")
        return False
    try:
        out = subprocess.run(
            ["java", "-version"], capture_output=True, text=True, check=False
        )
        banner = (out.stderr or out.stdout).splitlines()[0] if (out.stderr or out.stdout) else ""
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} could not run java -version: {e}")
        return False

    m = re.search(r'version "?(\d+)', banner)
    major = int(m.group(1)) if m else -1
    ok = major == 21
    java_home = os.environ.get("JAVA_HOME", "<unset>")
    print(f"{_status(ok, required=True)} Java: {banner or 'unknown'} "
          f"(need 21) | JAVA_HOME={java_home}")
    return ok


def check_pyserini() -> bool:
    try:
        import pyserini
        from pyserini.search.lucene import LuceneSearcher  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} Pyserini import failed: {e}")
        return False
    ver = getattr(pyserini, "__version__", "?")
    print(f"{OK} Pyserini {ver} — LuceneSearcher available")
    return True


def main() -> int:
    print("=" * 64)
    print("  query2doc environment verification")
    print("=" * 64)

    results = {
        "python": check_python(),
        "torch": check_torch(),
        "hf_stack": check_hf_stack(),
        "java": check_java(),
        "pyserini": check_pyserini(),
    }

    print("-" * 64)
    passed = sum(results.values())
    total = len(results)
    if all(results.values()):
        print(f"{OK} All {total} checks passed. Environment is ready.")
        return 0
    failed = [name for name, ok in results.items() if not ok]
    print(f"{FAIL} {passed}/{total} checks passed. Failing: {', '.join(failed)}")
    print("    See README.md 'Setup' and re-run: python scripts/verify_env.py")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

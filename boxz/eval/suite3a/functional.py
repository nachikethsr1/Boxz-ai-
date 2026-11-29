"""Functional execution checks: does the generated code actually *behave*?

The Phase 3A suite mostly asked "is the required construct present?".  That is a
weak question: a model can write ``console.log`` in a valid block without ever
printing the right thing.  This module runs the code.

Three probes, each answering a behavioural question:

``python_behavior``  Run a Python snippet, feed it stdin, compare stdout.
``js_behavior``      Run a JavaScript snippet under Node, feed it stdin, compare stdout.
``dom_behavior``     Load an HTML page plus a script in a jsdom document, click
                     things, and read the resulting DOM back.

Every probe reports ``status="unavailable"`` when its toolchain is missing
rather than passing or failing.  A missing Node is not a model that cannot
write JavaScript, and a benchmark that confuses the two is worse than useless.

Sandboxing
----------
Each probe runs in a fresh temporary directory with a rebuilt environment, no
inherited stdin (or a fixed stdin the test supplies), a hard timeout, and a
bounded output buffer.  Generated code is never imported into the harness
process.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ProbeResult",
    "run_python_behavior",
    "run_js_behavior",
    "run_dom_behavior",
    "probe_available",
    "PROBE_DIR",
    "MAX_OUTPUT_BYTES",
]

#: Where the optional jsdom harness lives, relative to the repository root.
PROBE_DIR = Path(__file__).resolve().parents[3] / "tools" / "browser_probe"

#: Generated code that prints more than this is treated as runaway.
MAX_OUTPUT_BYTES = 64 * 1024

#: Default behavioural timeout.  Shorter than the 10 s used for one-liners
#: because a behavioural check runs the same snippet shape many times.
DEFAULT_TIMEOUT = 8


@dataclass
class ProbeResult:
    """Outcome of one behavioural probe."""

    passed: bool
    status: str          # "ok" | "unavailable" | "error"
    detail: str = ""
    stdout: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {"passed": self.passed, "status": self.status,
                "detail": self.detail, "stdout": self.stdout[:400]}


def _clean_env(tmpdir: str) -> Dict[str, str]:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "LANG": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NODE_OPTIONS": "--max-old-space-size=256",
        # Node's own env access stays available; nothing from the caller leaks.
    }


def _run(cmd: Sequence[str], tmpdir: str, stdin_text: str,
         timeout: int) -> Tuple[bool, str, str, str]:
    """Run a command in ``tmpdir``.  Returns (ok, stdout, stderr, status)."""
    try:
        proc = subprocess.run(
            list(cmd), cwd=tmpdir, env=_clean_env(tmpdir),
            input=stdin_text.encode("utf-8") if stdin_text else b"",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "", "", f"timeout after {timeout}s"
    except OSError as exc:
        return False, "", "", f"unavailable: could not start ({exc.__class__.__name__})"

    if len(proc.stdout) > MAX_OUTPUT_BYTES:
        return False, "", "", f"output exceeded {MAX_OUTPUT_BYTES} bytes"
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        lines = [ln for ln in err.strip().splitlines() if ln.strip()]
        tail = lines[-1][:220] if lines else "no stderr"
        return False, out, err, f"exit {proc.returncode}: {tail}"
    return True, out, err, "ok"


def _normalise(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _matches(stdout: str, expect: str, mode: str) -> bool:
    if mode == "exact":
        return _normalise(stdout) == _normalise(expect)
    if mode == "regex":
        import re
        return re.search(expect, stdout, re.S) is not None
    # default: every expected line appears in order somewhere in stdout
    got = _normalise(stdout)
    return _normalise(expect) in got


def run_python_behavior(code: str, expect: str, stdin_text: str = "",
                        mode: str = "contains",
                        timeout: int = DEFAULT_TIMEOUT) -> ProbeResult:
    """Execute ``code`` with Python and compare stdout."""
    tmpdir = tempfile.mkdtemp(prefix="boxz-pybeh-")
    try:
        path = os.path.join(tmpdir, "snippet.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)
        ok, out, _err, status = _run([sys.executable, "-I", "-S", path],
                                     tmpdir, stdin_text, timeout)
        if status.startswith("unavailable"):
            return ProbeResult(False, "unavailable", status)
        if not ok:
            return ProbeResult(False, "ok", status, out)
        good = _matches(out, expect, mode)
        return ProbeResult(good, "ok",
                           "stdout matched" if good else f"stdout was {out[:160]!r}", out)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def node_available() -> bool:
    return shutil.which("node") is not None


def run_js_behavior(code: str, expect: str, stdin_text: str = "",
                    mode: str = "contains",
                    timeout: int = DEFAULT_TIMEOUT) -> ProbeResult:
    """Execute ``code`` with Node and compare stdout."""
    node = shutil.which("node")
    if node is None:
        return ProbeResult(False, "unavailable", "unavailable: node is not installed")
    tmpdir = tempfile.mkdtemp(prefix="boxz-jsbeh-")
    try:
        path = os.path.join(tmpdir, "snippet.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)
        ok, out, _err, status = _run([node, "--no-warnings", path],
                                     tmpdir, stdin_text, timeout)
        if not ok:
            return ProbeResult(False, "ok", status, out)
        good = _matches(out, expect, mode)
        return ProbeResult(good, "ok",
                           "stdout matched" if good else f"stdout was {out[:160]!r}", out)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# DOM behaviour
# ---------------------------------------------------------------------------
def dom_harness_available() -> bool:
    """True when Node *and* the optional jsdom harness are both installed."""
    if not node_available():
        return False
    return (PROBE_DIR / "probe.mjs").exists() and (PROBE_DIR / "node_modules" / "jsdom").exists()


def probe_available(kind: str) -> bool:
    """Availability of a behavioural probe kind, for tests and reporting."""
    if kind == "python_behavior":
        return True
    if kind == "js_behavior":
        return node_available()
    if kind == "dom_behavior":
        return dom_harness_available()
    return False


def run_dom_behavior(html: str, script: str, actions: Sequence[Dict],
                     read: Dict, wait_ms: int = 20,
                     timeout: int = DEFAULT_TIMEOUT) -> ProbeResult:
    """Load ``html`` + ``script`` in jsdom, perform ``actions``, read ``read``.

    ``actions`` is a list of ``{"click": "#id"}`` / ``{"set": {...}}`` /
    ``{"eval": "..."}`` operations performed in order.  ``read`` is
    ``{"text": {name: selector}, "style": {name: {...}}, "count": {...},
    "exists": {...}}``.
    """
    if not dom_harness_available():
        return ProbeResult(False, "unavailable",
                           "unavailable: jsdom harness not installed "
                           "(npm install --prefix tools/browser_probe)")
    node = shutil.which("node")
    payload = json.dumps({
        "html": html, "script": script, "actions": list(actions),
        "read": read, "wait_ms": wait_ms,
    })
    tmpdir = tempfile.mkdtemp(prefix="boxz-dom-")
    try:
        proc = subprocess.run(
            [node, str(PROBE_DIR / "probe.mjs")],
            cwd=str(PROBE_DIR), env=_clean_env(tmpdir), input=payload.encode("utf-8"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ProbeResult(False, "ok", f"timeout after {timeout}s")
    except OSError as exc:
        return ProbeResult(False, "unavailable", f"unavailable: {exc.__class__.__name__}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        return ProbeResult(False, "error",
                           f"harness exit {proc.returncode}: {(err[-1] if err else '')[:200]}")
    try:
        data = json.loads(proc.stdout.decode("utf-8", "replace") or "{}")
    except json.JSONDecodeError:
        return ProbeResult(False, "error", "harness produced invalid JSON")
    if not data.get("ok"):
        return ProbeResult(False, "ok", str(data.get("error") or "harness reported failure"),
                           json.dumps(data.get("dom", {}))[:400])
    return ProbeResult(True, "ok", "page behaved", json.dumps(
        {"dom": data.get("dom", {}), "styles": data.get("styles", {})})[:800])

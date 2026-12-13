"""Read-only, allow-listed execution sandbox for system inspection commands and /proc, /sys reads."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Strict allow-list: binary -> permitted exact argument tuples (no shell=True, no user-controlled flags)
ALLOWED_COMMANDS: dict[str, set[tuple[str, ...]]] = {
    "lscpu": {("-J",), ()},
    "lsblk": {("-J", "-o", "NAME,MODEL,TRAN,ROTA,SIZE,TYPE,MOUNTPOINT"), ("-b", "-d", "-o", "NAME,MODEL,TRAN,ROTA,SIZE")},
    "free": {("-b",), ("-h",)},
    "lspci": {("-nnk",), ("-nn",)},
    "dmidecode": {("-t", "memory"), ("-t", "system")},
}

ALLOWED_READ_PREFIXES: tuple[str, ...] = ("/proc/", "/sys/")
ALLOWED_PROC_FILES: set[str] = {
    "/proc/meminfo",
    "/proc/cpuinfo",
    "/proc/version",
}

MAX_OUTPUT_BYTES = 256_000
DEFAULT_TIMEOUT_SECONDS = 3.0


class SecurityPolicyError(ValueError):
    """Raised when a requested command or file read violates the read-only allow-list."""


@dataclass
class CommandResult:
    command: list[str]
    status: str  # "ok" | "permission_denied" | "missing_tool" | "error"
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None


def validate_command(argv: list[str]) -> tuple[str, tuple[str, ...]]:
    if not argv:
        raise SecurityPolicyError("Empty command is not allowed.")
    binary = argv[0]
    if "/" in binary or "\\" in binary:
        raise SecurityPolicyError(f"Path-qualified binaries are not allowed: {binary!r}")
    if binary not in ALLOWED_COMMANDS:
        raise SecurityPolicyError(f"Command {binary!r} is not in the read-only allow-list.")
    args = tuple(argv[1:])
    if args not in ALLOWED_COMMANDS[binary]:
        raise SecurityPolicyError(f"Arguments {args!r} are not allow-listed for {binary!r}.")
    return binary, args


def validate_read_path(path_str: str) -> Path:
    if "\x00" in path_str:
        raise SecurityPolicyError("Null byte in path.")
    raw = Path(path_str)
    if not raw.is_absolute():
        raise SecurityPolicyError(f"Only absolute paths under /proc or /sys are allowed: {path_str!r}")
    # Check lexical normalization first to catch '..' traversal even on non-Linux hosts
    parts = raw.parts
    if ".." in parts:
        raise SecurityPolicyError(f"Path traversal ('..') is forbidden: {path_str!r}")
    normalized = str(raw)
    if not normalized.startswith(ALLOWED_READ_PREFIXES):
        raise SecurityPolicyError(f"Path {path_str!r} is outside /proc and /sys.")
    if normalized.startswith("/proc/") and normalized not in ALLOWED_PROC_FILES:
        raise SecurityPolicyError(f"/proc file {path_str!r} is not in the allow-list.")
    return raw


def run_allowlisted_command(argv: list[str], *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> CommandResult:
    """Execute an allow-listed read-only command with shell=False and output caps."""
    binary, args = validate_command(argv)
    resolved = shutil.which(binary)
    if not resolved:
        return CommandResult(command=[binary, *args], status="missing_tool", stderr=f"{binary} is not installed")

    try:
        proc = subprocess.run(
            [resolved, *args],
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except PermissionError as exc:
        return CommandResult(command=[binary, *args], status="permission_denied", stderr=str(exc))
    except subprocess.TimeoutExpired:
        return CommandResult(command=[binary, *args], status="error", stderr="Command timed out")
    except OSError as exc:
        return CommandResult(command=[binary, *args], status="error", stderr=str(exc))

    stdout = proc.stdout[:MAX_OUTPUT_BYTES]
    stderr = proc.stderr[:MAX_OUTPUT_BYTES]
    if proc.returncode != 0:
        err_lower = stderr.lower()
        if "permission denied" in err_lower or "must be root" in err_lower or "/dev/mem" in err_lower:
            return CommandResult(
                command=[binary, *args],
                status="permission_denied",
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
            )
        return CommandResult(
            command=[binary, *args],
            status="error",
            stdout=stdout,
            stderr=stderr,
            returncode=proc.returncode,
        )

    return CommandResult(
        command=[binary, *args],
        status="ok",
        stdout=stdout,
        stderr=stderr,
        returncode=0,
    )


def read_allowlisted_file(path_str: str) -> CommandResult:
    """Read a validated /proc or /sys file safely without following escaping symlinks."""
    target = validate_read_path(path_str)
    try:
        resolved = target.resolve(strict=True)
        resolved_str = str(resolved)
        if not resolved_str.startswith(ALLOWED_READ_PREFIXES):
            raise SecurityPolicyError(f"Symlink escapes /proc or /sys: {resolved_str}")
        content = resolved.read_text(encoding="utf-8", errors="replace")[:MAX_OUTPUT_BYTES]
        return CommandResult(command=["read", path_str], status="ok", stdout=content, returncode=0)
    except PermissionError as exc:
        return CommandResult(command=["read", path_str], status="permission_denied", stderr=str(exc))
    except FileNotFoundError as exc:
        return CommandResult(command=["read", path_str], status="missing_tool", stderr=str(exc))
    except OSError as exc:
        return CommandResult(command=["read", path_str], status="error", stderr=str(exc))

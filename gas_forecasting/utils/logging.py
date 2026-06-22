"""Logging helpers for mirrored console and file output."""

from __future__ import annotations

import os
import sys
import io
import logging


class TeeStream(io.TextIOBase):
    """Write text to the original console stream and to a file at the same time."""

    def __init__(self, console_stream: io.TextIOBase, file_stream: io.TextIOBase) -> None:
        super().__init__()
        self.console_stream = console_stream
        self.file_stream = file_stream

    @property
    def encoding(self) -> str:
        """Expose the console encoding so libraries can inspect it safely."""
        return getattr(self.console_stream, "encoding", "utf-8")

    def write(self, data: str) -> int:
        """Mirror written text to both destinations."""
        self.console_stream.write(data)
        self.file_stream.write(data)
        return len(data)

    def flush(self) -> None:
        """Flush both the console and the file stream."""
        self.console_stream.flush()
        self.file_stream.flush()

    def isatty(self) -> bool:
        """Preserve the console TTY behavior when available."""
        return bool(getattr(self.console_stream, "isatty", lambda: False)())


_STDOUT_FILE_HANDLE: io.TextIOBase | None = None
_STDERR_FILE_HANDLE: io.TextIOBase | None = None
_CONFIGURED_STDOUT_PATH: str | None = None


def reset_root_logger() -> None:
    """Close experiment logging handles and restore original console streams."""
    global _STDOUT_FILE_HANDLE, _STDERR_FILE_HANDLE, _CONFIGURED_STDOUT_PATH

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        root_logger.removeHandler(handler)

    if _STDOUT_FILE_HANDLE is not None:
        try:
            _STDOUT_FILE_HANDLE.close()
        except Exception:
            pass
        _STDOUT_FILE_HANDLE = None

    if _STDERR_FILE_HANDLE is not None:
        try:
            _STDERR_FILE_HANDLE.close()
        except Exception:
            pass
        _STDERR_FILE_HANDLE = None

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    _CONFIGURED_STDOUT_PATH = None


def setup_root_logger(output_dir: str, level: int = logging.INFO) -> str:
    """Configure mirrored console/file logging for one experiment output directory.

    The configuration is process-global. If logging has already been configured
    for the same ``stdout.txt`` path, this function reuses the existing setup
    instead of attaching duplicate handlers. When the output directory changes,
    the previous handlers and file handles are replaced with a new setup that
    writes to the new directory.
    """
    global _STDOUT_FILE_HANDLE, _STDERR_FILE_HANDLE, _CONFIGURED_STDOUT_PATH

    os.makedirs(output_dir, exist_ok=True)
    stdout_path = os.path.join(output_dir, "stdout.txt")

    if _CONFIGURED_STDOUT_PATH == stdout_path:
        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        for handler in root_logger.handlers:
            handler.setLevel(level)
        return stdout_path

    reset_root_logger()

    # Get the root logger and clear any existing handlers.
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Define the log format for both console and file output.
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    # Configure the root logger to write to both the console and the new file stream.
    console_handler = logging.StreamHandler(sys.__stdout__)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(stdout_path, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # Ensure that any direct writes to sys.stdout or sys.stderr are also captured in the log file.
    _STDOUT_FILE_HANDLE = open(stdout_path, "a", encoding="utf-8", buffering=1)
    _STDERR_FILE_HANDLE = open(stdout_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = TeeStream(sys.__stdout__, _STDOUT_FILE_HANDLE)
    sys.stderr = TeeStream(sys.__stderr__, _STDERR_FILE_HANDLE)

    logging.captureWarnings(True)
    _CONFIGURED_STDOUT_PATH = stdout_path
    return stdout_path

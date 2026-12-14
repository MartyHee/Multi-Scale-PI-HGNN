"""Lock helpers: active locks are respected; stale PID locks are reclaimed."""
from __future__ import annotations

import os
import time
from pathlib import Path


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # Never send a signal on Windows; unknown permission is treated active.
        try:
            import psutil
            return bool(psutil.pid_exists(pid))
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def acquire_lock(path: Path, *, wait_sec: float = 0.0) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + float(wait_sec)
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
            os.close(fd)
            return
        except FileExistsError:
            try:
                txt = path.read_text(encoding="utf-8").split()
                pid = int(txt[0]) if txt else -1
            except Exception:
                pid = -1
            if not _pid_alive(pid):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if time.time() >= deadline:
                raise RuntimeError(f"active lock held by pid {pid}: {path}")
            time.sleep(1.0)


def release_lock(path: Path) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass

"""Exclusive cache ownership, durable publication and split runs for resumable evaluations."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .paths import ROOT


@contextmanager
def cache_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as fh:
        fh.seek(0, os.SEEK_END)
        if not fh.tell():
            fh.write(b'0')
            fh.flush()
        fh.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit(f'Another process owns {path}; wait for it before retrying') from exc
        try:
            yield
        finally:
            fh.seek(0)
            if os.name == 'nt':
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary names also allow independent kinds to finish together.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name + '.', suffix='.tmp', delete=False) as fh:
        json.dump(value, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
        tmp = Path(fh.name)
    tmp.replace(path)


def append_jsonl_once(path, row):
    """A restart after the append but before its marker must not append twice."""
    path = Path(path)
    with cache_lock(path.with_suffix(path.suffix + '.lock')):
        if path.exists():
            for line in path.read_text().splitlines():
                previous = json.loads(line)  # fail closed on damaged evidence
                if previous.get('run_id') == row['run_id']:
                    if previous != row:
                        raise SystemExit(f'Conflicting published result for {row["run_id"]} in {path}')
                    return
        with path.open('a') as fh:
            fh.write(json.dumps(row) + '\n')
            fh.flush()
            os.fsync(fh.fileno())


def run_parts(command, folder: Path, parts: int, jobs: int, load) -> list:
    """Run every part k (1..parts) of a split evaluation whose result ``folder/KofN.json`` is missing, at most ``jobs``
    processes at once, each logging to ``KofN.log``; then return ``load(k, path)`` of every part. ``command(k)`` is
    part k's command line; ``load`` checks a result file (existing ones first) and returns it."""
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f"{k}of{parts}.json" for k in range(1, parts + 1)]
    for k, f in enumerate(files, 1):
        if f.exists():
            load(k, f)
    todo = [k for k, f in enumerate(files, 1) if not f.exists()]
    no_window = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    running = []
    try:
        while todo or running:
            while todo and len(running) < jobs:
                k = todo.pop(0)
                log = open(folder / f"{k}of{parts}.log", "a", encoding="utf-8")
                try:
                    proc = subprocess.Popen(command(k), cwd=str(ROOT), stdout=log,
                                            stderr=subprocess.STDOUT, creationflags=no_window)
                except BaseException:
                    log.close()
                    raise
                running.append((k, proc, log))
            time.sleep(5)
            for item in [r for r in running if r[1].poll() is not None]:
                running.remove(item)
                item[2].close()
                if item[1].returncode != 0:
                    raise SystemExit(f"part {item[0]} of {parts} failed (see {folder / f'{item[0]}of{parts}.log'})")
    finally:
        for _, proc, log in running:
            if proc.poll() is None:
                if os.name == "nt":  # the venv's python.exe is a launcher: stop its child too
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                                   creationflags=no_window)
                else:
                    proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log.close()
    return [load(k, f) for k, f in enumerate(files, 1)]

"""Measure wall time and summed peak RSS for a command's process tree."""

from __future__ import annotations

import resource
import subprocess
import sys
import time
from pathlib import Path


def _process_table() -> tuple[dict[int, int], dict[int, int]]:
    children: dict[int, int] = {}
    rss: dict[int, int] = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        pid = int(path.name)
        try:
            stat = (path / "stat").read_text(errors="replace")
            # Field 4 is ppid; the final space is after field 52 on modern Linux.
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            status = (path / "status").read_text(errors="replace")
            vmrss = next((int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")), 0)
        except (OSError, ValueError, IndexError):
            continue
        children[pid] = ppid
        rss[pid] = vmrss
    return children, rss


def _tree_rss(root: int) -> int:
    children, rss = _process_table()
    descendants = {root}
    changed = True
    while changed:
        changed = False
        for pid, ppid in children.items():
            if ppid in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True
    return sum(rss.get(pid, 0) for pid in descendants)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    log_path: Path | None = None
    if len(args) > 3 and args[0] == "--log" and args[2] == "--":
        log_path = Path(args[1])
        args = args[3:]
    if not args:
        raise SystemExit("usage: measure_command.py [--log PATH --] CMD...")
    started = time.time()
    if log_path is None:
        proc = subprocess.Popen(args)
    else:
        log = log_path.open("w")
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    peak_mib = 0.0
    while proc.poll() is None:
        peak_mib = max(peak_mib, _tree_rss(proc.pid) / 1024)
        time.sleep(0.20)
    peak_mib = max(peak_mib, _tree_rss(proc.pid) / 1024)
    rc = proc.returncode
    if log_path is not None:
        log.close()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(
        f"rc={rc} wall_sec={time.time() - started:.2f} "
        f"tree_peak_rss_mib={peak_mib:.1f} direct_child_peak_rss_mib={usage.ru_maxrss / 1024:.1f}"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# coding: utf-8
"""Run a batch script as a subprocess with a timestamped log file.

The parent deliberately imports neither torch nor numpy: the batch
scripts run SPARC in a child process, and a torch-loaded parent is
known to segfault its SPARC children on Windows (see tests/fixtures
seeding pattern).

Usage:
    python tools/run_logged.py --log LOGFILE script.py [args...]

Each stdout/stderr line of the child is written to LOGFILE prefixed
with a local timestamp, and echoed to the parent stdout. The final
line records the child return code and wall duration.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True, help="log file path")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="child command line (everything after --log ...)")
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("empty child command", file=sys.stderr)
        return 2

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] START: {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in proc.stdout:
            stamp = f"[{datetime.now():%H:%M:%S}] {line.rstrip()}"
            log.write(stamp + "\n")
            log.flush()
            print(stamp, flush=True)
        ret = proc.wait()
        dt = time.perf_counter() - t0
        h, rem = divmod(dt, 3600)
        m, s = divmod(rem, 60)
        log.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] END: return code {ret}, "
                  f"wall {int(h):02d}:{int(m):02d}:{s:04.1f}\n")
    print(f"[run_logged] return code {ret}, wall {dt:.1f} s, log: {log_path}")
    return ret


if __name__ == "__main__":
    sys.exit(main())

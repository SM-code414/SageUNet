"""CSV log helpers (no torch dependency, so they can be unit-tested anywhere).

A restarted run never leaves duplicated epochs in the logs, and status.json reports the training time without validation.
"""
import csv
import os


def read_log(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_log(path, rows):
    if not rows:
        if os.path.exists(path):
            os.remove(path)
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def truncate_log(path, max_epoch):
    """Keep only rows with epoch <= max_epoch (max_epoch <= 0 deletes the log).  Used on (re)start so a log
    never contains epochs that will be re-run."""
    if max_epoch <= 0:
        if os.path.exists(path):
            os.remove(path)
        return
    rows = [r for r in read_log(path) if int(float(r["epoch"])) <= max_epoch]
    write_log(path, rows)


def column(path, name, cast=float):
    return [cast(r[name]) for r in read_log(path) if r.get(name) not in (None, "")]

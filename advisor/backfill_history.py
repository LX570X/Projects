#!/usr/bin/env python3
"""One-off backfill of data/signals_history.csv from the git history of
advisor/data/signals.json (contract 10).

Every committed version of signals.json becomes one row per signal:
  run_utc     the file's generated_at_utc (commit time if missing), ISO UTC
  bar_date    the signal's own bar_date when present (new engine); otherwise the
              date of the run: UTC for crypto, Dubai (UTC+4) for UAE stocks
  signal_live the signal's signal_live, else signal
  score_ctx   the signal's score_ctx, else 0
  status      the signal's status, else RATED (INSUFFICIENT DATA / STALE DATA /
              EVENT-PINNED rows get that label instead, so they are not
              mistaken for ratings)
  core_score, stale_runs  as recorded ('' when the old engine had none)

Rows already in --out that were not produced from git (e.g. appended by the
ledger on runs that are not in this checkout's history) are kept; the result is
sorted by run_utc. evaluate.py dedupes by (ticker, bar_date) keeping the last.

Usage:
  python3 advisor/backfill_history.py [--repo DIR] [--out PATH] [--replace] [--dry-run]
Stdlib only.
"""
import argparse
import csv
import io
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
REL_PATH = "advisor/data/signals.json"
DUBAI = timezone(timedelta(hours=4))
HISTORY_HEADER = ["run_utc", "bar_date", "ticker", "kind", "source", "last", "score",
                  "core_score", "score_ctx", "signal", "signal_live", "status", "stale_runs"]
UNRATED = ("INSUFFICIENT DATA", "STALE DATA", "EVENT-PINNED")


def _to_dt(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(float(v), timezone.utc)
        s = str(v).strip()
        if not s:
            return None
        if s[-1] in "Zz":
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError, TypeError):
        return None


def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _cell(v):
    """Same text form as ledger.append_signals_history."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v) if math.isfinite(v) else ""
    return str(v)


def git_versions(repo, rel_path=REL_PATH):
    """[(sha, commit_iso)] oldest first."""
    out = subprocess.run(["git", "-C", repo, "log", "--format=%H%x09%cI", "--", rel_path],
                         capture_output=True, text=True, check=True).stdout
    vers = []
    for line in out.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2 and parts[0]:
            vers.append((parts[0], parts[1]))
    vers.reverse()
    return vers


def git_show_json(repo, sha, rel_path=REL_PATH):
    r = subprocess.run(["git", "-C", repo, "show", f"{sha}:{rel_path}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def rows_from_doc(doc, commit_iso=None):
    """History rows (dicts keyed by HISTORY_HEADER) of one signals.json document."""
    if not isinstance(doc, dict):
        return []
    run = _to_dt(doc.get("generated_at_utc")) or _to_dt(commit_iso)
    if run is None:
        return []
    run_s = _iso(run)
    rows, seen = [], set()
    for s in doc.get("signals") or []:
        if not isinstance(s, dict) or not s.get("ticker"):
            continue
        t = str(s["ticker"])
        if t in seen:
            continue
        seen.add(t)
        kind = s.get("kind") or ""
        tz = timezone.utc if kind == "crypto" else DUBAI
        bar_date = s.get("bar_date") or run.astimezone(tz).date().isoformat()
        signal = s.get("signal")
        status = s.get("status") or ("RATED" if signal not in UNRATED else signal)
        row = {
            "run_utc": run_s,
            "bar_date": bar_date,
            "ticker": t,
            "kind": kind,
            "source": s.get("source"),
            "last": s.get("last"),
            "score": s.get("score"),
            "core_score": s.get("core_score"),
            "score_ctx": s.get("score_ctx") if s.get("score_ctx") is not None else 0,
            "signal": signal,
            "signal_live": s.get("signal_live") or signal,
            "status": status,
            "stale_runs": s.get("stale_runs"),
        }
        rows.append({k: _cell(v) for k, v in row.items()})
    return rows


def read_existing(path):
    """(header, rows) of an existing CSV; ([], []) if absent/empty."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            content = f.read()
    except FileNotFoundError:
        return [], []
    if not content.strip():
        return [], []
    rd = csv.DictReader(io.StringIO(content))
    return list(rd.fieldnames or []), list(rd)


def merge_rows(backfilled, existing):
    """Backfilled rows plus existing rows whose (run_utc, ticker) is not backfilled,
    sorted by run_utc (stable)."""
    have = {(r["run_utc"], r["ticker"]) for r in backfilled}
    keep = []
    for r in existing:
        run = _to_dt(r.get("run_utc"))
        key = (_iso(run) if run else (r.get("run_utc") or ""), r.get("ticker") or "")
        if key not in have:
            keep.append(r)
    allr = list(backfilled) + keep

    def sk(r):
        run = _to_dt(r.get("run_utc"))
        return run.timestamp() if run else float("-inf")
    return sorted(allr, key=sk), len(keep)


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n", extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def backfill(repo, out, replace=False, dry_run=False, rel_path=REL_PATH, log=print):
    vers = git_versions(repo, rel_path)
    rows, bad, seen_runs = [], 0, set()
    for sha, ci in vers:
        doc = git_show_json(repo, sha, rel_path)
        if doc is None:
            bad += 1
            continue
        rs = rows_from_doc(doc, ci)
        if not rs:
            continue
        run = rs[0]["run_utc"]
        if run in seen_runs:          # same file content re-committed
            continue
        seen_runs.add(run)
        rows.extend(rs)
    header, existing = ([], []) if replace else read_existing(out)
    merged, kept = merge_rows(rows, existing)
    hdr = list(HISTORY_HEADER) + [h for h in header if h not in HISTORY_HEADER]
    log(f"{len(vers)} versions of {rel_path}, {bad} unreadable, {len(seen_runs)} runs, "
        f"{len(rows)} backfilled rows, {kept} existing rows kept, {len(merged)} total")
    if not dry_run:
        write_csv(out, hdr, merged)
        log(f"wrote {out}")
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backfill signals_history.csv from git history.")
    ap.add_argument("--repo", default=os.path.dirname(HERE))
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "signals_history.csv"))
    ap.add_argument("--path", default=REL_PATH, help="repo-relative path of signals.json")
    ap.add_argument("--replace", action="store_true", help="ignore rows already in --out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    try:
        backfill(args.repo, args.out, args.replace, args.dry_run, args.path)
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"backfill failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

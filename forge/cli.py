"""Command line harness.

    python -m forge list
    python -m forge run   <task> [--target starter|solution|PATH]
    python -m forge check <task|--all>

`run` executes a task's verifier against a target directory.
`check` is the quality gate for the tasks themselves: the starter must fail
at least one test (the bug is real) yet pass at least one (the failure is
targeted, not a broken import), and the reference solution must pass all.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"


def task_dirs() -> list[Path]:
    return sorted(p for p in TASKS.iterdir() if (p / "meta.yaml").exists())


def resolve_task(name: str) -> Path:
    for p in task_dirs():
        if p.name == name or p.name.split("_", 1)[0] == name:
            return p
    raise SystemExit(f"unknown task: {name}")


def resolve_target(task: Path, target: str) -> Path:
    if target in ("starter", "solution"):
        return task / target
    return Path(target).resolve()


def run_verifier(task: Path, target: Path) -> tuple[int, int, int, str]:
    env = dict(os.environ, FORGE_TARGET=str(target), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(task / "verifier"), "-q", "-rA",
         "-p", "no:cacheprovider", "--no-header"],
        env=env, capture_output=True, text=True, cwd=ROOT,
    )
    out = proc.stdout + proc.stderr
    passed = len(re.findall(r"^PASSED ", out, re.M))
    failed = len(re.findall(r"^(?:FAILED|ERROR) ", out, re.M))
    return proc.returncode, passed, failed, out


def cmd_list(_: argparse.Namespace) -> int:
    for t in task_dirs():
        meta = yaml.safe_load((t / "meta.yaml").read_text(encoding="utf-8"))
        print(f"{t.name:28} {meta['difficulty']:7} {meta['title']}")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    task = resolve_task(a.task)
    code, passed, failed, out = run_verifier(task, resolve_target(task, a.target))
    print(out)
    print(f"[{task.name}] target={a.target} passed={passed} failed={failed}")
    return code


def check_one(task: Path) -> bool:
    ok = True
    _, sp, sf, _ = run_verifier(task, task / "starter")
    if sf < 1 or sp < 1:
        print(f"FAIL {task.name}: starter must fail some and pass some (passed={sp} failed={sf})")
        ok = False
    code, pp, pf, out = run_verifier(task, task / "solution")
    if code != 0 or pf != 0 or pp < 1:
        print(f"FAIL {task.name}: solution must pass all (passed={pp} failed={pf})")
        print(out)
        ok = False
    if ok:
        print(f"ok   {task.name}: starter passed {sp}, failed {sf}; solution passed {pp}")
    return ok


def cmd_check(a: argparse.Namespace) -> int:
    tasks = task_dirs() if a.all else [resolve_task(a.task)]
    results = [check_one(t) for t in tasks]
    return 0 if all(results) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="forge")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--target", default="starter")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("check")
    c.add_argument("task", nargs="?")
    c.add_argument("--all", action="store_true")
    c.set_defaults(fn=cmd_check)
    a = p.parse_args(argv)
    if a.cmd == "check" and not a.all and not a.task:
        p.error("give a task or --all")
    return a.fn(a)

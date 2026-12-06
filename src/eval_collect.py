import json
import os
import re
import shutil
import subprocess
import tempfile

TEST_PATTERN = r"(^|/)(tests?|spec|specs|__tests__)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$|Tests?\.[a-z]+$"
SIZES = {1: (30, 1), 2: (120, 3), 3: (400, 6)}
SIZE_NAMES = {1: "small: up to 30 lines in 1 file", 2: "medium: up to 120 lines in up to 3 files", 3: "large: up to 400 lines in up to 6 files"}
MECHANICAL = ("refactor", "chore", "style", "perf", "build")


class CollectError(Exception):
    pass


def git(repo, *args, timeout=60, check=False):
    done = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode != 0:
        raise CollectError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done


def locate(project):
    project = os.path.abspath(os.path.expanduser(project))
    top = git(project, "rev-parse", "--show-toplevel").stdout.strip()
    if not top:
        raise CollectError(f"{project} is not inside a Git repository")
    prefix = os.path.relpath(project, top)
    return project, top, "" if prefix == "." else prefix


def detect_test_command(project):
    def has(name):
        return os.path.exists(os.path.join(project, name))
    if has("package.json"):
        try:
            with open(os.path.join(project, "package.json"), encoding="utf-8") as handle:
                if (json.load(handle).get("scripts") or {}).get("test"):
                    return "npm test --silent"
        except (OSError, ValueError):
            pass
    if has("Cargo.toml"):
        return "cargo test --quiet"
    if has("go.mod"):
        return "go test ./..."
    if has("pytest.ini") or has("conftest.py") or has("tox.ini") or has("pyproject.toml") or has("tests"):
        python = ".venv/bin/python" if has(".venv/bin/python") else "python3"
        return f"{python} -m pytest -q -x"
    if has("Makefile"):
        with open(os.path.join(project, "Makefile"), encoding="utf-8", errors="replace") as handle:
            if re.search(r"^test:", handle.read(), re.M):
                return "make test"
    return None


def instructions_file(project):
    for name in ("AGENTS.md", "CLAUDE.md"):
        if os.path.isfile(os.path.join(project, name)):
            return name
    return "AGENTS.md"


def size_class(lines, files):
    for difficulty, (max_lines, max_files) in SIZES.items():
        if lines <= max_lines and files <= max_files:
            return difficulty
    return None


def candidates(top, prefix, tests, scan):
    args = ["log", "--no-merges", f"-n{scan}", "--format=%H%x09%s"]
    if prefix:
        args += ["--", prefix]
    pattern = re.compile(tests)
    out = []
    for line in git(top, *args, timeout=120, check=True).stdout.splitlines():
        sha, _, subject = line.partition("\t")
        parents = git(top, "rev-list", "--parents", "-n1", sha).stdout.split()
        if len(parents) != 2:
            continue
        stat = git(top, "diff-tree", "--no-commit-id", "-r", "--numstat", "--no-renames", sha).stdout.splitlines()
        status = dict(row.split("\t", 1)[::-1] for row in git(top, "diff-tree", "--no-commit-id", "-r", "--name-status", "--no-renames", sha).stdout.splitlines() if "\t" in row)
        code, checks, lines, binary = [], [], 0, False
        for row in stat:
            added, deleted, path = row.split("\t", 2)
            if added == "-":
                binary = True
                break
            if pattern.search(path):
                if status.get(path) in ("A", "M"):
                    checks.append(path)
            else:
                code.append(path)
                lines += int(added) + int(deleted)
        if binary or not code or not checks:
            continue
        if prefix and not all(path.startswith(prefix + "/") for path in code + checks):
            continue
        difficulty = size_class(lines, len(code))
        if difficulty is None or lines < 3:
            continue
        out.append({"sha": sha, "parent": parents[1], "subject": subject, "code": code, "checks": checks, "lines": lines, "difficulty": difficulty, "kind": kind_of(subject), "area": area_of(subject, code, prefix)})
    return out


def kind_of(subject):
    match = re.match(r"([a-z]+)", subject.lower())
    word = match.group(1) if match else ""
    if word in ("fix", "bugfix", "hotfix"):
        return "fix"
    if word in ("feat", "feature", "add"):
        return "feature"
    if word in MECHANICAL:
        return "refactor"
    return "other"


def area_of(subject, code, prefix):
    scope = re.match(r"[a-z]+\(([^)]+)\)", subject.lower())
    if scope:
        return scope.group(1)
    first = os.path.relpath(code[0], prefix) if prefix else code[0]
    return os.path.dirname(first) or "."


def run_score(command, cwd, timeout):
    try:
        done = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return done.returncode == 0, (done.stdout + done.stderr)[-600:]


def validate(top, candidate, command, work, timeout, log=print):
    path = tempfile.mkdtemp(prefix="validate-", dir=work)
    shutil.rmtree(path)
    sha = candidate["sha"]
    if git(top, "worktree", "add", "--detach", path, candidate["parent"], timeout=300).returncode != 0:
        return "worktree failed"
    try:
        for check in candidate["checks"]:
            blob = git(top, "show", f"{sha}:{check}", timeout=60)
            target = os.path.join(path, check)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as handle:
                handle.write(blob.stdout)
        passed, tail = run_score(command, path, timeout)
        if passed:
            return "the new checks already pass before the change"
        git(path, "checkout", "-f", "--detach", sha, timeout=300)
        for attempt in (1, 2):
            passed, tail = run_score(command, path, timeout)
            if not passed:
                return f"the checks fail after the change (run {attempt}): {tail.strip().splitlines()[-1] if tail.strip() else ''}"
        return None
    finally:
        git(top, "worktree", "remove", "--force", path, timeout=300)
        shutil.rmtree(path, ignore_errors=True)
        git(top, "worktree", "prune")


def commit_info(top, sha, tests):
    sha = git(top, "rev-parse", "--verify", f"{sha}^{{commit}}", check=True).stdout.strip()
    parents = git(top, "rev-list", "--parents", "-n1", sha).stdout.split()
    if len(parents) != 2:
        raise CollectError(f"{sha[:9]} is a merge or a root commit")
    subject = git(top, "log", "-1", "--format=%s", sha).stdout.strip()
    pattern = re.compile(tests)
    status = [row.split("\t") for row in git(top, "diff-tree", "--no-commit-id", "-r", "--name-status", "--no-renames", sha).stdout.splitlines() if "\t" in row]
    checks = [path for state, path in status if state in ("A", "M") and pattern.search(path)]
    code = [path for state, path in status if not pattern.search(path)]
    return {"sha": sha, "parent": parents[1], "subject": subject, "checks": checks, "code": code}

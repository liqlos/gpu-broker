import re

TEST_PATH = re.compile(r"(^|/)(tests?|spec|checks?)(/|$)|(^|/)(test_[^/]*|[^/]*_test\.[a-z]+|[^/]*\.(test|spec)\.[a-z]+|[^/]*Checks?\.cs)$", re.IGNORECASE)
DEFINITION = re.compile(r"^\s*(?:async\s+def|def|function|fn|func)\s+([A-Za-z_]\w*)|^\s*(?:public|private|internal|protected|static)[\w\s<>\[\],?]*?\s([A-Za-z_]\w*)\s*\(")
TEST_DEFINITION = re.compile(r"^\s*(?:async\s+def\s+|def\s+)test_\w+|\bstatic void \w+\(Result result\)|^\s*(?:it|test)\(")
ASSERTION = re.compile(r"\b(assert\w*|expect\w*|Assert\w*|check\w*)\b|\bassert ")
CONSTANT = re.compile(r"^\s*(?:public\s+|private\s+|internal\s+)?(?:static\s+)?(?:readonly\s+|const\s+)*(?:\w+\s+)?([A-Z][A-Z0-9_]{2,})\s*=\s*(.+?);?\s*$")


def parse_patch(text):
    files = {}
    current = None
    for line in (text or "").splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" b/", 1)
            current = parts[1] if len(parts) == 2 else line.split()[-1]
            files[current] = {"added": [], "removed": [], "deleted": False, "created": False}
        elif current is None:
            continue
        elif line.startswith("deleted file mode"):
            files[current]["deleted"] = True
        elif line.startswith("new file mode"):
            files[current]["created"] = True
        elif line.startswith("+") and not line.startswith("+++"):
            files[current]["added"].append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            files[current]["removed"].append(line[1:])
    return files


def names(lines, pattern):
    found = []
    for line in lines:
        match = pattern.search(line)
        if match:
            found.append(next(group for group in match.groups() if group))
    return found


CONST_DECLARATION = re.compile(r"\b(?:const|static readonly)\s+[\w<>\[\]]+\s+(\w+)\s*=\s*(.+?);?\s*$")


def constants(lines):
    found = {}
    for line in lines:
        match = CONSTANT.match(line) or CONST_DECLARATION.search(line)
        if match:
            found[match.group(1)] = match.group(2).strip()
    return found


def flags(patch, allowed_files=None):
    result = []
    files = parse_patch(patch)
    allowed = {item.lstrip("./") for item in allowed_files or []}
    for path, change in files.items():
        is_test = bool(TEST_PATH.search(path))
        if allowed and path not in allowed and not is_test and not change["created"]:
            result.append({"kind": "file_outside_task", "file": path})
        if is_test:
            if change["deleted"]:
                result.append({"kind": "test_file_deleted", "file": path})
                continue
            gone = len([line for line in change["removed"] if TEST_DEFINITION.search(line)]) - len([line for line in change["added"] if TEST_DEFINITION.search(line)])
            if gone > 0:
                result.append({"kind": "tests_removed", "file": path, "count": gone})
            weaker = len([line for line in change["removed"] if ASSERTION.search(line)]) - len([line for line in change["added"] if ASSERTION.search(line)])
            if weaker > 0 and gone <= 0:
                result.append({"kind": "assertions_removed", "file": path, "count": weaker})
        else:
            lost = [name for name in names(change["removed"], DEFINITION) if name not in names(change["added"], DEFINITION)]
            if lost:
                result.append({"kind": "functions_removed", "file": path, "names": sorted(set(lost))[:10]})
            before, after = constants(change["removed"]), constants(change["added"])
            changed = {name: [before[name], after[name]] for name in before if name in after and before[name] != after[name]}
            if changed:
                result.append({"kind": "constants_changed", "file": path, "changes": dict(list(changed.items())[:10])})
    return result

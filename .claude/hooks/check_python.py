"""
Claude Code hook: after Claude edits a .py file, check it for syntax errors.

Runs on its own (see .claude/settings.json). It reads the file without running it.
Exit 0 = fine. Exit 2 = Claude is shown the error so it can fix it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    data = json.loads(sys.stdin.buffer.read())
    file_path = data.get("tool_input", {}).get("file_path", "")
    path = Path(file_path)
    if path.suffix != ".py" or not path.is_file():
        return 0
    try:
        compile(path.read_bytes(), str(path), "exec")
    except (SyntaxError, ValueError) as err:
        line = getattr(err, "lineno", None)
        where = f" line {line}" if line else ""
        print(f"Syntax error in {path.name}{where}: {ascii(str(err))}. Fix it before moving on.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

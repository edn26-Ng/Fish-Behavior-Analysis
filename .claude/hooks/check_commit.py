"""
Claude Code hook: block a git commit whose message does not follow our format.

    type(scope): description        e.g.  fix(capture): skip dark first second

Runs on its own before Claude's shell commands (see .claude/settings.json).
Exit 0 = allow. Exit 2 = block, and Claude is shown the reason.

To change the rules, edit TYPES and MAX_LENGTH below.
Limits: only checks commits made by Claude Code, not by people. If the message can't be
read from the command (for example it is in a variable or a file), the commit is allowed.
"""

from __future__ import annotations

import json
import re
import shlex
import sys

TYPES = (
    "feat",      # adds something new
    "fix",       # repairs something broken
    "docs",      # changes only documentation
    "refactor",  # reorganizes code without changing what it does
    "test",      # adds or changes tests
    "chore",     # upkeep that doesn't change how the code works
    "perf",      # makes the code faster
    "style",     # changes only formatting
    "build",     # changes how the project is installed or its packages
    "ci",        # changes automatic checks that run on GitHub
    "revert",    # undoes an earlier commit
)
MAX_LENGTH = 72  # characters in the first line

FORMAT = re.compile(rf"^({'|'.join(TYPES)})(\([a-z0-9._/-]+\))?!?: \S")
AUTOMATIC = ("Merge ", 'Revert "', "fixup! ", "squash! ")  # written by git itself
HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n[ \t]*\2\b", re.DOTALL)
GIT_OPTIONS_WITH_VALUE = ("-C", "-c", "--git-dir", "--work-tree")


def drop_unrelated_heredocs(command: str) -> str:
    """Remove text being written to other files, so 'git commit' inside it is ignored."""

    def keep_or_drop(match: re.Match) -> str:
        line = command[command.rfind("\n", 0, match.start()) + 1:match.start()]
        return match.group(0) if "commit" in line else ""

    return HEREDOC.sub(keep_or_drop, command)


def split_commands(command: str) -> list[list[str]]:
    """Split a shell line into separate commands, each a list of words."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    commands = [[]]
    for word in lexer:
        if word and set(word) <= set(";&|()\n"):
            commands.append([])
        else:
            commands[-1].append(word)
    return commands


def commit_arguments(words: list[str]) -> list[str] | None:
    """Return what follows 'git commit', or None if this is another command."""
    names = [w.replace("\\", "/").rsplit("/", 1)[-1] for w in words]
    start = next((i for i, n in enumerate(names) if n in ("git", "git.exe")), None)
    if start is None:
        return None
    i = start + 1
    while i < len(words) and words[i].startswith("-"):
        i += 2 if words[i] in GIT_OPTIONS_WITH_VALUE else 1
    return words[i + 1:] if i < len(words) and words[i] == "commit" else None


def find_message(args: list[str]) -> str | None:
    """Return the first -m / --message value, or None if there isn't one."""
    for i, arg in enumerate(args):
        following = args[i + 1] if i + 1 < len(args) else None
        if arg == "--message":
            return following
        if arg.startswith("--message="):
            return arg.split("=", 1)[1]
        short = re.match(r"^-[aesvqnp]*m(.*)$", arg, re.DOTALL)  # -m, -am, -m"text"
        if short:
            return short.group(1) or following
    return None


def first_line(message: str) -> str | None:
    """First line of the message, or None if the shell would fill it in later."""
    heredoc = HEREDOC.search(message)
    if heredoc:
        message = heredoc.group(3)
    elif message.startswith("@\n"):  # PowerShell here-string
        message = message[2:]
    elif message.startswith("$"):
        return None
    return message.strip().split("\n", 1)[0].strip()


def problem_with(subject: str) -> str | None:
    if subject.startswith(AUTOMATIC):
        return None
    if not FORMAT.match(subject):
        return "it must look like 'type(scope): description'"
    if len(subject) > MAX_LENGTH:
        return f"the first line is {len(subject)} characters (limit {MAX_LENGTH})"
    return None


def main() -> int:
    data = json.loads(sys.stdin.buffer.read())
    command = data.get("tool_input", {}).get("command", "")
    if "commit" not in command:
        return 0
    try:
        commands = split_commands(drop_unrelated_heredocs(command))
    except ValueError:  # unusual quoting we can't read
        return 0
    for words in commands:
        args = commit_arguments(words)
        message = find_message(args) if args is not None else None
        subject = first_line(message) if message is not None else None
        problem = problem_with(subject) if subject is not None else None
        if problem:
            print(
                f"Commit blocked: {problem}.\n"
                f"Message was: {ascii(subject)}\n"
                f"Allowed types: {', '.join(TYPES)}. The (scope) is optional and lowercase.\n"
                "Example: fix(capture): skip dark first second",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

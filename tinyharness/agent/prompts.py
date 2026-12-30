"""The system prompt: prompts/system.md plus user-provided AGENTS.md context."""

from __future__ import annotations

import datetime
import platform
import shutil
import subprocess
from collections.abc import Collection
from pathlib import Path

from tinyharness.llm.types import SESSION_FACTS
from tinyharness.paths import home_dir, project_dir
from tinyharness.prompts import load_prompt


def instruction_sources(working_dir: Path) -> list[Path]:
    """Instruction files, lowest precedence first: managed, user, then each folder from the
    repository's root down to the working directory (a subfolder's rules refine the root's,
    so launching in `src/` still gets the repo's AGENTS.md), then the
    private per-project ones. Outside a git repository only the working directory counts,
    so a stray AGENTS.md in a parent folder (your home) doesn't apply to everything."""
    return [
        Path("/etc/tinyharness/AGENTS.md"),
        home_dir() / "AGENTS.md",
        *(folder / "AGENTS.md" for folder in _repo_folders(working_dir)),
        project_dir(working_dir) / "AGENTS.md",
        working_dir / "AGENTS.local.md",
    ]


def repo_root(working_dir: Path) -> Path:
    """The git repository's root, or the working directory outside a repository."""
    return _repo_folders(working_dir)[0]


def _repo_folders(working_dir: Path) -> list[Path]:
    """The working directory and its parents up to the git repository's root, root first."""
    here = working_dir.resolve()
    chain = [here]
    for parent in here.parents:
        if (chain[-1] / ".git").exists():  # a directory, or a file in a worktree or submodule
            return chain[::-1]
        chain.append(parent)
    return [here]


def load_instructions(working_dir: Path) -> str:
    chunks: list[str] = []
    seen: set[Path] = set()
    for path in instruction_sources(working_dir):
        try:
            resolved = path.resolve()
            if resolved in seen or not path.is_file():
                continue
            seen.add(resolved)
            chunks.append(
                f"# Context: {path}\n\n{path.read_text(encoding='utf-8', errors='replace').strip()}"
            )
        except OSError:
            continue
    return "\n\n---\n\n".join(chunks)


def environment(working_dir: Path, *, shell_hints: bool = True) -> str:
    """Facts about the machine a model otherwise guesses wrong: which userland its commands
    meet (BSD on macOS: `sed -i ''`, no `timeout`), which Python command exists, and whether
    this is a git repository. Worked out once per session, so the prompt stays cacheable."""
    lines = ["# Environment"]
    system = platform.system()
    if system == "Darwin" and shell_hints:
        lines.append(
            f"- OS: macOS {platform.mac_ver()[0]}. Commands are the BSD versions: `sed -i ''` takes "
            "a suffix argument, and there is no GNU `timeout` (the Bash tool's timeout limits a command)."
        )
    else:
        version = platform.mac_ver()[0] if system == "Darwin" else platform.release()
        lines.append(f"- OS: {system} {version}")
    if shell_hints:
        shell = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
        lines.append(f"- Shell for Bash: {shell}")
        if shutil.which("python3") and not shutil.which("python"):
            lines.append("- Python: run `python3` (there is no `python` command)")
    branch = _git(working_dir, "branch", "--show-current")
    if branch is not None:
        lines.append(f"- Git: the working directory is a repository, on branch `{branch or '(detached)'}`")
    else:
        lines.append("- Git: the working directory is not a git repository")
    return "\n".join(lines)


def _git(cwd: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


NO_INSTRUCTIONS = "This project has no instructions file (AGENTS.md); don't look for one."


def build_system_prompt(
    working_dir: Path,
    scratch_dir: Path,
    *,
    model_name: str,
    model_id: str,
    provider: str,
    extra: str = "",
    enabled_tools: Collection[str] | None = None,
) -> str:
    # What stays the same comes first and what changes per session (the scratch folder,
    # the date) last, so a new session reuses the provider's cached prefix of the old one.
    shell_hints = enabled_tools is None or "Bash" in enabled_tools
    parts = [
        load_prompt(
            "system", enabled_tools=enabled_tools, model_name=model_name, model_id=model_id, provider=provider
        )
    ]
    parts.append(environment(working_dir, shell_hints=shell_hints))
    if context := load_instructions(working_dir):
        parts.append(f"# Instructions (AGENTS.md)\n\n{context}")
    else:  # say so, or the model goes looking for one
        parts.append(NO_INSTRUCTIONS)
    if extra:
        parts.append(extra)
    parts.append(
        f"{SESSION_FACTS}\n"
        f"Working directory: {working_dir} (files you create go here unless the user says otherwise, "
        "and so do the scripts and sources that produce them, such as a notebook's generator or a "
        "page's build script, so the user can rerun or change them)\n"
        f"Scratch directory, deleted when the session ends: {scratch_dir} (only for throwaway "
        "files: downloads to inspect, logs, screenshots, quick experiments."
        + (
            " Tools such as pip, npm and Playwright already keep their downloads in a persistent cache: "
            "don't point them here"
            if shell_hints
            else ""
        )
        + f")\nToday's date: {datetime.date.today().isoformat()}"
    )
    return "\n\n".join(parts)

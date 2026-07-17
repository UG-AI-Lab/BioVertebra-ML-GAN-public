# biovertebra/core/utils_log.py
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent] + list(here.parents):
        if (p / "pyproject.toml").exists() or (p / ".git").exists():
            return p
    return here.parents[2]


def _detect_entry_file(entry_file: Optional[Union[str, Path]]) -> Path:
    if entry_file is not None:
        return Path(entry_file).resolve()

    try:
        import __main__  # type: ignore
        main_file = getattr(__main__, "__file__", None)
        if main_file:
            return Path(main_file).resolve()
    except Exception:
        pass

    arg0 = Path(sys.argv[0])
    if arg0.exists():
        return arg0.resolve()

    return Path.cwd().resolve() / "_interactive"


def setup_logging(
        *,
        entry_file: Optional[Union[str, Path]] = None,
        log_root: str = "logs",
        level: int = logging.INFO,
        logger_name: Optional[str] = None,
        force: bool = False,
) -> logging.Logger:
    project_root = _project_root()
    entry = _detect_entry_file(entry_file)

    root = logging.getLogger()
    root.setLevel(level)

    already = getattr(root, "_utils_log_configured", False)
    if already and not force:
        return logging.getLogger(logger_name or entry.stem)

    if already and force:
        prev_handlers = getattr(root, "_utils_log_handlers", [])
        for h in list(prev_handlers):
            try:
                root.removeHandler(h)
                h.close()
            except Exception:
                pass

    try:
        rel_folder = entry.parent.relative_to(project_root)
    except ValueError:
        rel_folder = Path("_external")

    if str(rel_folder) == ".":
        rel_folder = Path("_root")

    script_name = entry.stem
    log_dir = project_root / log_root / rel_folder / script_name
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = log_dir / f"{timestamp}.log"

    fmt_file = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    fmt_console = logging.Formatter("%(levelname)s: %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt_file)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt_console)

    root.addHandler(fh)
    root.addHandler(ch)

    root._utils_log_configured = True  # type: ignore[attr-defined]
    root._utils_log_file = str(log_file)  # type: ignore[attr-defined]
    root._utils_log_handlers = [fh, ch]  # type: ignore[attr-defined]

    logging.getLogger(__name__).info("=== STARTED: %s ===", script_name)
    logging.getLogger(__name__).info("Log file saved to: %s", log_file)

    return logging.getLogger(logger_name or script_name)

"""
utils/logger.py
===============
Centralised logging setup for RegimeShift.

Loads configuration from config/logging.yaml and bootstraps the root logger.
All modules should obtain their loggers via:

    from utils.logger import get_logger
    log = get_logger(__name__)

This ensures consistent formatting, level control, and log rotation across
the entire codebase without any per-module boilerplate.
"""

from __future__ import annotations

import logging
import logging.config
import logging.handlers
import os
from pathlib import Path
from typing import Optional

import yaml


_INITIALIZED: bool = False
_CONFIG_PATH: Path = Path(__file__).parent.parent / "config" / "logging.yaml"


def setup_logging(
    config_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
) -> None:
    """
    Initialise the logging system from a YAML configuration file.

    This function is idempotent: calling it multiple times has no effect after
    the first successful invocation.

    Parameters
    ----------
    config_path : Path, optional
        Path to the YAML logging config. Defaults to config/logging.yaml.
    log_dir : Path, optional
        Directory in which rotating log files will be written.
        Defaults to reports/ (relative to project root).
    """
    global _INITIALIZED
    if _INITIALIZED:
        return

    cfg_path = config_path or _CONFIG_PATH
    log_dir = log_dir or (Path(__file__).parent.parent / "reports")
    log_dir.mkdir(parents=True, exist_ok=True)

    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

        # Patch the log file path to use the resolved log_dir
        for handler_cfg in config.get("handlers", {}).values():
            if "filename" in handler_cfg:
                handler_cfg["filename"] = str(
                    log_dir / Path(handler_cfg["filename"]).name
                )

        logging.config.dictConfig(config)
    else:
        # Fallback: basic console logging if config file is missing
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        logging.warning(
            "Logging config not found at %s — using basic configuration.",
            cfg_path,
        )

    _INITIALIZED = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger, initialising the logging system if needed.

    Parameters
    ----------
    name : str
        Logger name, conventionally ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
    """
    setup_logging()
    return logging.getLogger(name)

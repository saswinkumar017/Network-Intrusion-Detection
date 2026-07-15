"""
Utility functions and constants for the Network Intrusion Detection project.
Provides helper functions for logging, terminal colors, and general utilities.
"""

import os
import sys
import logging
from datetime import datetime


# ANSI color codes for terminal output
COLORS = {
    "HEADER": "\033[95m",
    "BLUE": "\033[94m",
    "CYAN": "\033[96m",
    "GREEN": "\033[92m",
    "YELLOW": "\033[93m",
    "RED": "\033[91m",
    "BOLD": "\033[1m",
    "UNDERLINE": "\033[4m",
    "END": "\033[0m",
}


def colored(text, color):
    """Wrap text in ANSI color codes for terminal display."""
    return f"{COLORS.get(color, '')}{text}{COLORS['END']}"


def setup_logger(name="nid", log_file=None):
    """Configure and return a logger instance.

    Args:
        name: Logger name
        log_file: Optional path to write log file

    Returns:
        logging.Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file:
        fh = logging.FileHandler(log_file, mode="w")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def ensure_dir(path):
    """Create directory if it does not exist.

    Args:
        path: Directory path to ensure exists
    """
    os.makedirs(path, exist_ok=True)


def timestamp():
    """Return current timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

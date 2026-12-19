"""Load settings from config/kitchenguard.yaml and config/zones.yaml."""

from pathlib import Path

import yaml

# This file is <project>/edge/kitchenguard/config.py, so the project is 2 levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "kitchenguard.yaml"
ZONES_PATH = PROJECT_ROOT / "config" / "zones.yaml"


def load_config(path=CONFIG_PATH):
    """Return the settings file as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_zones(path=ZONES_PATH):
    """Return {zone name: [[x, y], ...]}, or an empty dictionary if none are drawn."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("zones") or {}


def project_path(path):
    """Make a path from the config work no matter which folder we run from."""
    return PROJECT_ROOT / path

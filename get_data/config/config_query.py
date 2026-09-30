import os
import yaml
from yaml import CSafeLoader
from typing import Any

# ─────────────────────────────────────────────
# PATH HELPER — query config lives in this directory (get_data/config/)
# ─────────────────────────────────────────────
_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))

def get_query_config_path(filename: str) -> str:
    path = os.path.join(_CONFIG_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    return path

# ─────────────────────────────────────────────
# GENERIC YAML LOADER (CSafeLoader = libyaml C core)
# ─────────────────────────────────────────────
def _load_yaml(filename: str) -> Any:
    """Load YAML with CSafeLoader (libyaml C core). Called once when the module loads."""
    with open(get_query_config_path(filename), 'rb') as f:
        return yaml.load(f, Loader=CSafeLoader)

# ─────────────────────────────────────────────
# QUERY CONFIG (YAML) — query/training settings for get_data
# ─────────────────────────────────────────────
QUERY_CONFIG = _load_yaml('query_config.yaml')

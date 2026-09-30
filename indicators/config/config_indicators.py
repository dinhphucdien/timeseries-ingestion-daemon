import os
import yaml
from yaml import CSafeLoader
from typing import Any

# ─────────────────────────────────────────────
# PATH HELPER — config lives in this directory (indicators/config/)
# ─────────────────────────────────────────────
_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))

def get_indicators_config_path(filename: str) -> str:
    path = os.path.join(_CONFIG_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    return path

# ─────────────────────────────────────────────
# GENERIC YAML LOADER (CSafeLoader = libyaml C core)
# ─────────────────────────────────────────────
def _load_yaml(filename: str) -> Any:
    """Load YAML with CSafeLoader (libyaml C core). Called once when the module loads."""
    with open(get_indicators_config_path(filename), 'rb') as f:
        return yaml.load(f, Loader=CSafeLoader)

# ─────────────────────────────────────────────
# INDICATORS CONFIG — parameters for each indicator (lengths, mult, source)
# COMPUTE CONFIG    — dtype output
# ─────────────────────────────────────────────
INDICATORS_CONFIG = _load_yaml('indicators_config.yaml')
COMPUTE_CONFIG    = _load_yaml('compute_config.yaml')

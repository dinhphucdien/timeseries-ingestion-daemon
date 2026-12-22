import os
import orjson
from typing import Any

# ─────────────────────────────────────────────
# DATA ROOT — always inside the repo, independent of the machine
# ─────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

# Default: <repo>/data. TSD_DATA_ROOT is an opt-in override (unset by default)
# for storing data on another drive; no fallback points outside the repo.
DATABASE_ROOT_PATH = os.path.abspath(
    os.environ.get("TSD_DATA_ROOT") or os.path.join(PROJECT_ROOT, "data")
)

# Root TileDB group name — changing it HERE updates the entire pipeline (writer, reader, and tools).
DB_GROUP_NAME = "market_data"
DB_GROUP_ROOT = f"{DATABASE_ROOT_PATH}/{DB_GROUP_NAME}"


def build_array_path(market_category: str, symbol_category: str, symbol: str) -> str:
    """Absolute path of the TileDB array that stores one symbol.

    Layout: ``{data_root}/{group}/{market_category}/{symbol_category}/{symbol}``.
    Writer (``database``), reader (``get_data``) and the inspection tool all go
    through this helper, so the on-disk layout has exactly one definition.
    """
    return f"{DB_GROUP_ROOT}/{market_category}/{symbol_category}/{symbol}"


# ─────────────────────────────────────────────
# PATH HELPER
# ─────────────────────────────────────────────
_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'config'))

def get_config_path(filename: str) -> str:
    path = os.path.join(_CONFIG_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    return path

# ─────────────────────────────────────────────
# DAILY OPEN UTC — fixed 1D opening boundary at 00:00 UTC
# ─────────────────────────────────────────────
DAILY_OPEN = "00:00"

# ─────────────────────────────────────────────
# GENERIC JSON LOADER (avoid duplicating open/orjson code)
# ─────────────────────────────────────────────
def _load_json(filename: str) -> Any:
    """Load JSON with orjson (C core). Called once when the module loads."""
    with open(get_config_path(filename), 'rb') as f:
        return orjson.loads(f.read())

# ─────────────────────────────────────────────
# HISTORICAL DATA CONFIG
# Preserve the nested dict from JSON instead of copying each field manually;
# validate only that required keys exist at load time (fail fast).
# ─────────────────────────────────────────────
def load_historical_data_config() -> dict:
    return _load_json('historical_data_config.json')["historical_data"]

HISTORICAL_DATA_CONFIG = load_historical_data_config()

# ─────────────────────────────────────────────
# EXCHANGE CONFIGS
# ─────────────────────────────────────────────
def load_exchange_configs() -> dict:
    return _load_json('exchange_configs.json')["exchange_configs"]

EXCHANGE_CONFIGS = load_exchange_configs()

# ─────────────────────────────────────────────
# SYMBOLS CONFIG
# Keep the nested dict comprehension concise and clear.
# ─────────────────────────────────────────────
def _build_symbols_config(raw: dict) -> dict:
    return {
        market: {
            "active": md["active"],
            "symbols_config": {
                sc_name: {
                    "active": sc["active"],
                    "symbols": {
                        sym: {
                            "active": sd["active"],
                            "variants": {
                                v: {"active": vd["active"]}
                                for v, vd in sd["variants"].items()
                            },
                        }
                        for sym, sd in sc["symbols"].items()
                    },
                }
                for sc_name, sc in md["symbols_config"].items()
            },
        }
        for market, md in raw.items()
    }

SYMBOLS_CONFIG: dict = {
    "market": _build_symbols_config(_load_json('symbols_config.json')["market"])
}

# ─────────────────────────────────────────────
# TIMEFRAMES
# ─────────────────────────────────────────────
def _load_all_timeframes() -> tuple[dict, dict]:
    data = _load_json('all_timeframes.json')

    timeframes = {
        name: {
            "active":  td["active"],
            "active_featured": td.get("active_featured", False),
            "active_prediction": td.get("active_prediction", False),
            "minutes": td["minutes"],
            "seconds": td["seconds"],
            "hours":   td.get("hours", 0),
        }
        for name, td in data["timeframes"].items()
    }

    custom = {
        "enable": data["custom_timeframes"]["enable"],
        "custom_intervals": {
            name: {
                "active":  cd["active"],
                "active_featured": cd.get("active_featured", False),
                "active_prediction": cd.get("active_prediction", False),
                "minutes": cd.get("minutes", 0),
                "hours":   cd.get("hours", 0),
                "source":  cd["source"],
            }
            for name, cd in data["custom_timeframes"]["custom_intervals"].items()
        },
    }
    return timeframes, custom

TIMEFRAMES, CUSTOM_TIMEFRAMES = _load_all_timeframes()

# ─────────────────────────────────────────────
# DATABASE STRUCTURE
# Use a flat comprehension instead of repeating four nested loops.
# ─────────────────────────────────────────────
def _build_db_structure(symbols_config: dict) -> dict:
    return {
        DB_GROUP_NAME: {
            "market_categories": {
                market: {
                    "active": md["active"],
                    "symbol_categories": {
                        sc_name: {
                            "active": sc["active"],
                            "arrays": {
                                sym: {"active": sd["active"], "symbol": sym}
                                for sym, sd in sc["symbols"].items()
                            },
                        }
                        for sc_name, sc in md["symbols_config"].items()
                    },
                }
                for market, md in symbols_config["market"].items()
            }
        }
    }

DATABASE_STRUCTURE = _build_db_structure(SYMBOLS_CONFIG)

# QUERY CONFIG has MOVED to get_data/config/config_query.py (the query/training layer).

# ─────────────────────────────────────────────
# CONTINUOUS FETCH MODE (daemon driven by candle closes, not by a polling interval)
# Flatten {"<key>": {"value": x}} -> {"<key>": x} for direct use.
# A missing key (older config) falls back to its default without raising an error.
# ─────────────────────────────────────────────
_FETCH_MODE_DEFAULTS = {
    # Back-off ceiling while an exchange is late or unreachable (2, 4, 8... seconds up to this).
    "retry_max_seconds": 60,
    # RSS ceiling (MB) — when exceeded, continuous_fetch re-execs right after a fetch pass. 0 = disabled.
    # Needed because libtiledb 0.36.1 leaks ~15KB per sparse read, which cannot be fixed in-process.
    "rss_restart_mb": 1536,
}

def _load_fetch_mode() -> dict:
    raw = _load_json('continuous_fetch_mode.json')["fetch_mode"]
    return {k: raw.get(k, {}).get("value", d) for k, d in _FETCH_MODE_DEFAULTS.items()}

FETCH_MODE_CONFIG = _load_fetch_mode()
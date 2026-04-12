import os
import copy
from typing import Dict, Any, Optional
import yaml

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base (modifies base copy)."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(config_path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load default config and optionally merge a custom config file plus dict overrides."""
    with open(DEFAULT_CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)

    if config_path and os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            custom = yaml.safe_load(f) or {}
        config = deep_merge(config, custom)

    if overrides:
        config = deep_merge(config, overrides)

    return config

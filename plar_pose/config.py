import copy
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def deep_update(a, b):
    result = copy.deepcopy(a)
    for k, v in b.items():
        result[k] = deep_update(result[k], v) if isinstance(v, dict) and isinstance(result.get(k), dict) else copy.deepcopy(v)
    return result


def load_config(path=None, variant=None):
    path = Path(path or Path(__file__).parent / 'configs/default.yaml').resolve()
    cfg = yaml.safe_load(path.read_text())
    if cfg.get('extends'):
        base = (path.parent / cfg.pop('extends')).resolve()
        cfg = deep_update(load_config(base), cfg)
    if variant:
        if variant not in cfg['variants']:
            raise ValueError('Unknown variant: ' + variant)
        cfg = deep_update(cfg, cfg['variants'][variant])
        cfg['variant'] = variant
    return cfg


def resolve(path):
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

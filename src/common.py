"""Shared helpers: paths, config loading, JSON extraction, prompt filling."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

try:  # load API keys from .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def p(rel: str | Path) -> Path:
    return ROOT / rel


def load_yaml(rel: str) -> dict:
    with open(p(rel), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(rel: str | Path):
    with open(p(rel), encoding="utf-8") as f:
        return json.load(f)


def model_configs(names: list[str] | None = None, include_disabled: bool = False) -> list[dict]:
    cfgs = load_yaml("config/models.yaml")["models"]
    if names:
        by_name = {c["name"]: c for c in cfgs}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise SystemExit(f"Unknown model name(s) in config/models.yaml: {missing}")
        return [by_name[n] for n in names]
    return [c for c in cfgs if include_disabled or c.get("enabled")]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def short_hash(s: str, n: int = 10) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def fill(template: str, values: dict) -> str:
    """Replace {key} placeholders without touching other braces (the JSON example)."""
    out = template
    for k, v in values.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def load_prompt(task: str, version: str) -> str:
    name = "T3" if task == "T3" else "T1T2"
    with open(p(f"prompts/{name}_{version}.txt"), encoding="utf-8") as f:
        return f.read()


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> tuple[dict | None, bool]:
    """Pull the first JSON object out of a model reply (handles ```json fences, <think> blocks)."""
    if not text:
        return None, False
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.MULTILINE).strip()
    for candidate in (t, *(m.group(0) for m in _JSON_RE.finditer(t))):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except (json.JSONDecodeError, TypeError):
            continue
    return None, False


def append_csv(path: Path, row: dict, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_done_ids(path: Path, key: str) -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r[key] for r in csv.DictReader(f)}


def env(name: str) -> str | None:
    v = os.environ.get(name)
    return v.strip() if v else None

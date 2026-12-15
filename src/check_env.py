"""Check which models are reachable before you launch anything.

    python -m src.check_env               # enabled models
    python -m src.check_env --all         # every model in config/models.yaml
    python -m src.check_env --ping        # also send one tiny Darija prompt to each
    python -m src.check_env --ping --models gemini-4-argon atlas-chat-27b-local   # only these models
    python -m src.check_env --list-gemini # list Gemini model IDs available to your key
"""
from __future__ import annotations

import argparse

from .backends import make_backend
from .common import env, extract_json, model_configs

PING = 'Write one short sentence in Moroccan Darija, in Arabic letters, greeting a friend. Output: JSON {"text": "..."} only.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ping", action="store_true")
    ap.add_argument("--list-gemini", action="store_true")
    ap.add_argument("--models", nargs="*", help="only check these model names from config/models.yaml")
    a = ap.parse_args()

    if a.list_gemini:
        from google import genai

        client = genai.Client(api_key=env("GEMINI_API_KEY"))
        for m in client.models.list():
            if "generateContent" in (getattr(m, "supported_actions", None) or []):
                print(m.name)
        return

    print(f"{'model':28} {'backend':13} {'status':6}  detail")
    print("-" * 90)
    for cfg in (model_configs(a.models) if a.models else model_configs(include_disabled=a.all)):
        b = make_backend(cfg)
        ok, msg = b.available()
        tag = "OK" if ok else "--"
        detail = msg
        if ok:
            detail = f"version: {b.version()}"
            if a.ping:
                r = b.generate(PING, 0.7, 0.95, 1, 200, retries=1)
                obj, parsed = extract_json(r.text)
                answer = str(obj.get("text", obj.get("texte", ""))) if parsed else ""
                detail += f" | {r.latency_s}s | " + (answer[:60] if parsed else f"FAILED: {(r.error or r.text)[:160]}")
        flag = "" if cfg.get("enabled") else " (disabled)"
        print(f"{cfg['name'][:28]:28} {cfg['backend']:13} {tag:6}  {detail}{flag}")


if __name__ == "__main__":
    main()

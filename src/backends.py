"""One small adapter per provider. Every backend exposes the same .generate() call.

Each returns a GenResult with the raw text, latency, token usage and cost (if prices are set
in config/models.yaml), so all models are run with the SAME prompt and parameters (CDC 5.1).
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field

import requests

from .common import env


@dataclass
class GenResult:
    text: str = ""
    latency_s: float = 0.0
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    params_used: dict = field(default_factory=dict)


class Backend:
    key_env: str | None = None

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = cfg["model"]

    # --- override ---------------------------------------------------------
    def _call(self, prompt: str, temperature: float, top_p: float, seed: int, max_tokens: int) -> GenResult:
        raise NotImplementedError

    def available(self) -> tuple[bool, str]:
        if self.key_env and not env(self.key_env):
            return False, f"missing {self.key_env} in .env"
        return True, "ok"

    def version(self) -> str:
        """Exact version string to freeze (digest / commit hash / API id)."""
        return self.model

    # --- shared -----------------------------------------------------------
    def generate(self, prompt, temperature, top_p, seed, max_tokens=1024, retries=3) -> GenResult:
        last = None
        for attempt in range(retries):
            t0 = time.time()
            try:
                r = self._call(prompt, temperature, top_p, seed, max_tokens)
                r.latency_s = round(time.time() - t0, 3)
                r.cost_usd = self._cost(r)
                return r
            except Exception as e:  # network / rate limit: back off and retry
                last = f"{type(e).__name__}: {e}"
                msg = str(e)
                if "402" in msg or "depleted" in msg.lower() or "subscription" in msg.lower():
                    break   # no credit / no subscription: retrying cannot help, fail fast (the fallback model takes over)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate" in msg.lower():
                    time.sleep(30 * (attempt + 1))   # free-tier per-minute quota: wait it out
                else:
                    time.sleep(2 * (attempt + 1))
        return GenResult(error=last)

    def _cost(self, r: GenResult) -> float | None:
        pin, pout = self.cfg.get("price_in_per_mtok"), self.cfg.get("price_out_per_mtok")
        if pin is None or pout is None or r.tokens_in is None or r.tokens_out is None:
            return None
        return round((r.tokens_in * pin + r.tokens_out * pout) / 1e6, 6)


# --------------------------------------------------------------------------
class OllamaBackend(Backend):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.host = cfg.get("host") or env("OLLAMA_HOST") or "http://localhost:11434"
        if not self.host.startswith("http"):
            self.host = "http://" + self.host

    def _tags(self) -> list[dict]:
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        return r.json().get("models", [])

    def available(self):
        try:
            names = {m["name"] for m in self._tags()}
        except Exception as e:
            return False, f"Ollama not reachable at {self.host} ({e.__class__.__name__}) - run `ollama serve`"
        want = self.model if ":" in self.model.split("/")[-1] else self.model + ":latest"
        if self.model in names or want in names:
            return True, "ok"
        return False, f"not pulled - run: ollama pull {self.model}"

    def version(self):
        try:
            for m in self._tags():
                if m["name"] in (self.model, self.model + ":latest"):
                    return f"{m['name']}@{m.get('digest', '')[:12]}"
        except Exception:
            pass
        return self.model

    def _call(self, prompt, temperature, top_p, seed, max_tokens):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "top_p": top_p, "seed": seed, "num_predict": max_tokens},
        }
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        j = r.json()
        return GenResult(
            text=j["message"]["content"],
            tokens_in=j.get("prompt_eval_count"),
            tokens_out=j.get("eval_count"),
            cost_usd=0.0,
            params_used={"temperature": temperature, "top_p": top_p, "seed": seed},
        )

    def _cost(self, r):
        return 0.0


# --------------------------------------------------------------------------
class OpenAICompatBackend(Backend):
    """OpenAI, Hugging Face router, DeepSeek, Mistral, Groq, OpenRouter..."""

    default_base: str | None = None

    def __init__(self, cfg):
        super().__init__(cfg)
        self.key_env = cfg.get("api_key_env") or self.key_env
        self.base_url = cfg.get("base_url") or self.default_base

    def _client(self):
        from openai import OpenAI

        return OpenAI(api_key=env(self.key_env), base_url=self.base_url)

    def _call(self, prompt, temperature, top_p, seed, max_tokens):
        client = self._client()
        kwargs = dict(model=self.model, messages=[{"role": "user", "content": prompt}])
        params = {"temperature": temperature, "top_p": top_p, "seed": seed}
        try:
            resp = client.chat.completions.create(**kwargs, **params, max_tokens=max_tokens)
        except Exception as e:
            # Reasoning models (e.g. GPT-5 family) reject temperature/top_p/max_tokens: fall back
            # to provider defaults and RECORD that the parameters were not applied.
            if any(w in str(e).lower() for w in ("temperature", "top_p", "max_tokens", "unsupported")):
                params = {"seed": seed}
                resp = client.chat.completions.create(**kwargs, max_completion_tokens=max_tokens * 4)
                params["note"] = "provider default sampling (temperature not supported)"
            else:
                raise
        u = getattr(resp, "usage", None)
        return GenResult(
            text=resp.choices[0].message.content or "",
            tokens_in=getattr(u, "prompt_tokens", None),
            tokens_out=getattr(u, "completion_tokens", None),
            params_used=params,
        )


class OpenAIBackend(OpenAICompatBackend):
    key_env = "OPENAI_API_KEY"


class HFApiBackend(OpenAICompatBackend):
    key_env = "HF_TOKEN"
    default_base = "https://router.huggingface.co/v1"

    def version(self):
        return hf_commit(self.model)


# --------------------------------------------------------------------------
class AnthropicBackend(Backend):
    key_env = "ANTHROPIC_API_KEY"

    def _call(self, prompt, temperature, top_p, seed, max_tokens):
        import anthropic

        client = anthropic.Anthropic(api_key=env(self.key_env))
        # Claude: send temperature only (temperature and top_p together are not recommended).
        resp = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=min(temperature, 1.0),
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return GenResult(
            text=text,
            tokens_in=resp.usage.input_tokens,
            tokens_out=resp.usage.output_tokens,
            params_used={"temperature": temperature, "note": "top_p and seed not sent (not supported)"},
        )


# --------------------------------------------------------------------------
class GeminiBackend(Backend):
    key_env = "GEMINI_API_KEY"

    def _call(self, prompt, temperature, top_p, seed, max_tokens):
        from google import genai
        from google.genai import types

        # 120 s limit per call: without it a stuck request blocks a worker forever
        client = genai.Client(api_key=env(self.key_env), http_options=types.HttpOptions(timeout=120_000))
        is_gemma = self.model.startswith("gemma")
        kw = dict(temperature=temperature, top_p=top_p, max_output_tokens=max_tokens * 4)
        if not is_gemma:  # Gemma on the Gemini API has no JSON mode; the JSON is parsed from the text
            kw.update(seed=seed, response_mime_type="application/json")
        resp = client.models.generate_content(
            model=self.model, contents=prompt, config=types.GenerateContentConfig(**kw))
        um = getattr(resp, "usage_metadata", None)
        return GenResult(
            text=resp.text or "",
            tokens_in=getattr(um, "prompt_token_count", None),
            tokens_out=getattr(um, "candidates_token_count", None),
            params_used={"temperature": temperature, "top_p": top_p,
                         **({"note": "seed/JSON mode not supported for Gemma on Gemini API"} if is_gemma else {"seed": seed})},
        )


# --------------------------------------------------------------------------
class HFLocalBackend(Backend):
    """transformers on your own GPU (or Colab/Kaggle). Loaded once, reused."""

    _pipes: dict = {}

    def available(self):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False, "pip install -r requirements-local.txt"
        return True, "ok"

    def version(self):
        return hf_commit(self.model)

    def _pipe(self):
        if self.model not in self._pipes:
            from transformers import pipeline

            self._pipes[self.model] = pipeline(
                "text-generation", model=self.model, device_map="auto", torch_dtype="auto", token=env("HF_TOKEN")
            )
        return self._pipes[self.model]

    def _call(self, prompt, temperature, top_p, seed, max_tokens):
        from transformers import set_seed

        set_seed(seed)
        out = self._pipe()(
            [{"role": "user", "content": prompt}],
            max_new_tokens=min(max_tokens, 512),
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        text = out[0]["generated_text"][-1]["content"]
        return GenResult(text=text, cost_usd=0.0, params_used={"temperature": temperature, "top_p": top_p, "seed": seed})

    def _cost(self, r):
        return 0.0


# --------------------------------------------------------------------------
class MockBackend(Backend):
    """Fake model: lets you test every script without keys, GPU or internet."""

    AR = ["سلام", "واش", "نتا", "لاباس", "غادي", "نجي", "دابا", "شوية", "ديال", "الدار", "بزاف", "مزيان", "صافي", "واخا", "عافاك", "راه", "كنتسناك", "الخبز", "الماتش", "الليلة", "غدا", "فالصباح", "ماما"]
    LA = ["salam", "wach", "nta", "labas", "ghadi", "nji", "daba", "chwiya", "dyal", "dar", "bzaf", "mzyan", "safi", "wakha", "3afak", "rah", "kantsnak", "lkhobz", "match", "lyouma", "ghda", "f sba7", "mama"]
    FR = ["rendez-vous", "demain", "merci", "bon courage", "réunion", "ok", "à tout à l'heure", "le colis"]

    def _call(self, prompt, temperature, top_p, seed, max_tokens):
        rnd = random.Random(f"{seed}-{temperature}-{hash(prompt) % 10_000}")
        n = rnd.randint(5, 16)
        m = re.search(r"Écriture : (\w+)", prompt)
        script = m.group(1) if m else None

        def make(s):
            if s == "arabe":
                return " ".join(rnd.choice(self.AR) for _ in range(n))
            if s == "arabizi":
                return " ".join(rnd.choice(self.LA) for _ in range(n))
            words = [rnd.choice(self.AR) for _ in range(n // 2)] + [rnd.choice(self.LA + self.FR) for _ in range(n - n // 2)]
            rnd.shuffle(words)
            return " ".join(words)

        if script is None:  # T3 triplet
            import json

            text = json.dumps({"arabe": make("arabe"), "arabizi": make("arabizi"), "mixte": make("mixte"), "remarque": "mock"}, ensure_ascii=False)
        else:
            import json

            text = json.dumps({"texte": make(script), "remarque": "mock"}, ensure_ascii=False)
        time.sleep(0.001)
        return GenResult(text=text, tokens_in=len(prompt) // 4, tokens_out=len(text) // 4, cost_usd=0.0,
                         params_used={"temperature": temperature, "top_p": top_p, "seed": seed})


# --------------------------------------------------------------------------
def hf_commit(repo: str) -> str:
    try:
        from huggingface_hub import model_info

        return f"{repo}@{model_info(repo, token=env('HF_TOKEN')).sha[:12]}"
    except Exception:
        return repo


BACKENDS = {
    "ollama": OllamaBackend,
    "openai": OpenAIBackend,
    "openai_compat": OpenAICompatBackend,
    "hf_api": HFApiBackend,
    "hf_local": HFLocalBackend,
    "anthropic": AnthropicBackend,
    "gemini": GeminiBackend,
    "mock": MockBackend,
}


def make_backend(cfg: dict) -> Backend:
    try:
        return BACKENDS[cfg["backend"]](cfg)
    except KeyError:
        raise SystemExit(f"Unknown backend '{cfg['backend']}' for model {cfg['name']}")

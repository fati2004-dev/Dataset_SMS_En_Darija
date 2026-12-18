"""Generate the first 4 000 HAM SMS (production run, after the pilot fixed the roles - CDC 6 & 7).

    python -m src.generate_ham --plan-only          # build + save the plan (which model writes which SMS)
    python -m src.generate_ham                      # generate (resumable: Ctrl+C and rerun any time)
    python -m src.generate_ham --workers 4          # parallel calls (good for API models)
    python -m src.generate_ham --export-only        # rebuild JSON + CSV from what is already generated
    python -m src.generate_ham --target 50 --roles mock   # quick test without keys

Outputs (data/generated/):
    data/generated/ham_v1.json / .csv   the dataset (only these two files)
    data/work/ham_plan_v1.csv        frozen plan: scenario, écriture, longueur, registre, model for every SMS
    ham_v1.jsonl           append-only log of accepted SMS (source of truth, resumable)
    ham_v1_rejected.jsonl  every rejected attempt + reason (useful for the paper's methods section)
    ham_v1.json / .csv     final export with provenance + empty human-review columns
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from .backends import make_backend
from .common import extract_json, fill, load_json, load_prompt, load_yaml, model_configs, now_iso, p
from .metrics import char_shingles, conformity_issues, darija_score, detect_script, jaccard, length_ok

# English output (config: language: en). Internal values stay as before; they are translated
# in the prompt and in the exported JSON / CSV.
EN_VALUES = {
    "ecriture": {"arabe": "arabic", "arabizi": "arabizi", "mixte": "mixed"},
    "registre": {"familier": "informal", "neutre": "neutral", "formel": "formal"},
    "longueur": {"courte": "short", "moyenne": "medium", "longue": "long"},
    "role": {"generateur_principal": "main_generator", "generateur_secondaire": "secondary_generator", "secours": "fallback"},
    "statut_revue": {"a_relire": "to_review"},
}
EN_COLUMNS = {
    "sms_id": "sms_id", "scenario_id": "scenario_id", "famille": "family", "situation": "situation",
    "expediteur": "sender", "ville": "city", "ecriture": "script", "registre": "register",
    "classe_prevue": "intended_class", "longueur_demandee": "requested_length", "texte_original": "text",
    "remarque_modele": "model_note", "modele": "model", "version": "model_version", "fournisseur": "provider",
    "role": "role", "date_generation": "generated_at", "temperature": "temperature", "top_p": "top_p", "seed": "seed",
    "params_effectifs": "effective_params", "prompt_version": "prompt_version", "tentative": "attempt",
    "assistance_ia": "ai_assisted", "cout_usd": "cost_usd", "latence_s": "latency_s",
    "ecriture_detectee": "detected_script", "taux_darija_auto": "darija_score_auto",
    "darija_verdict_auto": "darija_verdict_auto", "longueur": "length_chars", "longueur_ok": "length_ok",
    "statut_revue": "review_status", "darija_ok": "darija_ok", "note_naturalite": "naturalness_score", "note_coherence": "coherence_score",
    "note_orthographe": "spelling_score", "note_registre": "register_score", "decision": "decision",
    "correction": "correction", "justification": "justification", "relecteur_id": "reviewer_id",
}


def to_english(rec: dict) -> dict:
    r = dict(rec)
    for field, m in EN_VALUES.items():
        if r.get(field) in m:
            r[field] = m[r[field]]
    if r.get("longueur_demandee") in EN_VALUES["longueur"]:
        r["longueur_demandee"] = EN_VALUES["longueur"][r["longueur_demandee"]]
    if r.get("ecriture_detectee") in EN_VALUES["ecriture"]:
        r["ecriture_detectee"] = EN_VALUES["ecriture"][r["ecriture_detectee"]]
    return {EN_COLUMNS.get(k, k): v for k, v in r.items()}


REVIEW_FIELDS = ["darija_ok", "note_naturalite", "note_coherence", "note_orthographe", "note_registre",
                 "decision", "correction", "justification", "relecteur_id"]


def exact_counts(split: dict, n: int, rnd: random.Random) -> list[str]:
    """Largest-remainder allocation, then shuffled: exact balance, reproducible."""
    tot = sum(split.values())
    raw = {k: v / tot * n for k, v in split.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    out = [k for k, c in counts.items() for _ in range(c)]
    rnd.shuffle(out)
    return out


def build_plan(cfg: dict, roles: list[dict]) -> list[dict]:
    rnd = random.Random(cfg["seed"])
    cat = load_json(cfg["catalog_file"])
    n = cfg["target"]
    situations = [(fam, i, s, d["expediteurs"]) for fam, d in cat["familles"].items() for i, s in enumerate(d["situations"])]
    # every situation used ~equally: cycle through a shuffled list
    sit_seq = []
    while len(sit_seq) < n:
        block = situations[:]
        rnd.shuffle(block)
        sit_seq += block
    ecr = exact_counts(cfg["ecriture_split"], n, rnd)
    lon = exact_counts(cfg["longueur_split"], n, rnd)
    reg = exact_counts(cfg["registre_split"], n, rnd)
    mod = exact_counts({r["model"]: r["share"] for r in roles}, n, rnd)
    role_of = {r["model"]: r.get("role", "") for r in roles}
    plan = []
    for k in range(n):
        fam, si, sit, senders = sit_seq[k]
        plan.append({
            "sms_id": f"HAM-{cfg['dataset_version']}-{k + 1:05d}",
            "scenario_id": f"{fam}-{si + 1:02d}",
            "famille": fam,
            "situation": sit,
            "expediteur": rnd.choice(senders),
            "ville": rnd.choice(cat["villes"]),
            "ecriture": ecr[k],
            "longueur": lon[k],
            "registre": reg[k],
            "modele_prevu": mod[k],
            "role": role_of[mod[k]],
            "temperature": rnd.choice(cfg["temperature_choices"]),
            "seed": cfg["seed"] * 10 + k,
        })
    return plan


def work_dir(cfg: dict):
    """Working files (frozen plan, resumable log, rejected attempts) live apart from the dataset."""
    d = p(cfg.get("work_dir", "data/work"))
    d.mkdir(parents=True, exist_ok=True)
    v, out = cfg["dataset_version"], p(cfg["out_dir"])
    for name in (f"ham_{v}.jsonl", f"ham_{v}_rejected.jsonl", f"ham_plan_{v}.csv"):  # files from older runs
        old, new = out / name, d / name
        if old.exists() and not new.exists() and old != new:
            old.replace(new)
    return d


class Generator:
    def __init__(self, cfg: dict, backends: dict, fallback: str | None):
        self.cfg, self.backends, self.fallback = cfg, backends, fallback
        out = p(cfg["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        v = cfg["dataset_version"]
        self.accepted_f = work_dir(cfg) / f"ham_{v}.jsonl"
        self.rejected_f = work_dir(cfg) / f"ham_{v}_rejected.jsonl"
        self.template = load_prompt("T1", cfg["prompt_version"])
        self.lock = threading.Lock()
        self.shingles: dict[str, list[set]] = {}
        self.done: set[str] = set()
        if self.accepted_f.exists():
            for line in open(self.accepted_f, encoding="utf-8"):
                r = json.loads(line)
                self.done.add(r["sms_id"])
                self.shingles.setdefault(r["famille"], []).append(char_shingles(r["texte_original"]))

    def prompt_for(self, s: dict) -> str:
        if self.cfg.get("language") == "en":
            return fill(self.template, {
                "famille": s["famille"], "situation": s["situation"], "classe": "HAM",
                "contexte": f"sender: {s['expediteur']}; city: {s['ville']}",
                "consentement": "not applicable (message expected by the recipient)",
                "registre": EN_VALUES["registre"][s["registre"]], "ecriture": EN_VALUES["ecriture"][s["ecriture"]],
                "longueur": EN_VALUES["longueur"][s["longueur"]],
            })
        return fill(self.template, {
            "famille": s["famille"], "situation": s["situation"], "classe": "HAM",
            "contexte": f"expéditeur : {s['expediteur']} ; ville : {s['ville']}",
            "consentement": "sans objet (message attendu par le destinataire)",
            "registre": s["registre"], "ecriture": s["ecriture"], "longueur": s["longueur"],
        })

    def check(self, text: str, s: dict) -> tuple[bool, str, dict]:
        det = detect_script(text)
        ds = darija_score(text)
        info = {"ecriture_detectee": det, "taux_darija_auto": ds["score"], "darija_verdict_auto": ds["is_darija"],
                "longueur": len(text), "longueur_ok": length_ok(text, s["longueur"], tolerance=0.5)}
        if not text.strip():
            return False, "vide", info
        if det != s["ecriture"]:
            return False, f"ecriture {det} != {s['ecriture']}", info
        # strict single-script rule: not one foreign letter in an arabe / arabizi SMS
        if s["ecriture"] == "arabe" and re.search(r"[A-Za-zÀ-ɏ]", text):
            return False, "lettre latine dans un SMS arabe", info
        if s["ecriture"] == "arabizi" and re.search(r"[؀-ۿ]", text):
            return False, "lettre arabe dans un SMS arabizi", info
        issues = conformity_issues(text)
        if issues:
            return False, "conformite: " + ",".join(issues), info
        if ds["is_darija"] is False:
            return False, "arabe standard / pas darija (heuristique)", info
        sh = char_shingles(text)
        with self.lock:
            if any(jaccard(sh, o) >= self.cfg["near_duplicate_threshold"] for o in self.shingles.get(s["famille"], [])):
                return False, "quasi-doublon", info
        return True, "", info

    def attempt_with(self, name: str, s: dict, prompt: str) -> dict | None:
        be = self.backends[name]
        for t in range(self.cfg["max_retries"]):
            seed = s["seed"] + 100_000 * t
            temp = min(1.0, s["temperature"] + 0.05 * t)
            r = be.generate(prompt, temp, self.cfg["top_p"], seed, self.cfg["max_tokens"])
            obj, parsed = extract_json(r.text)
            text = str((obj or {}).get("text", (obj or {}).get("texte", ""))).strip() if parsed else ""
            ok, reason, info = self.check(text, s) if parsed else (False, f"json invalide {r.error or ''}".strip(), {})
            if ok:
                with self.lock:  # re-check + register atomically
                    sh = char_shingles(text)
                    if any(jaccard(sh, o) >= self.cfg["near_duplicate_threshold"] for o in self.shingles.get(s["famille"], [])):
                        ok, reason = False, "quasi-doublon"
                    else:
                        self.shingles.setdefault(s["famille"], []).append(sh)
            if ok:
                return {
                    **{k: s[k] for k in ("sms_id", "scenario_id", "famille", "situation", "expediteur", "ville", "ecriture", "registre")},
                    "classe_prevue": "HAM",
                    "longueur_demandee": s["longueur"],
                    "texte_original": text,
                    "remarque_modele": (obj or {}).get("note", (obj or {}).get("remarque", "")),
                    "modele": name,
                    "version": be.version_cached,
                    "fournisseur": be.cfg.get("provider", ""),
                    "role": s["role"] if name == s["modele_prevu"] else "secours",
                    "date_generation": now_iso(),
                    "temperature": temp,
                    "top_p": self.cfg["top_p"],
                    "seed": seed,
                    "params_effectifs": json.dumps(r.params_used, ensure_ascii=False),
                    "prompt_version": f"T1T2_{self.cfg['prompt_version']}",
                    "tentative": t + 1,
                    "assistance_ia": True,
                    "cout_usd": r.cost_usd,
                    "latence_s": r.latency_s,
                    **info,
                    "statut_revue": "a_relire",
                    **{f: "" for f in REVIEW_FIELDS},
                }
            with self.lock, open(self.rejected_f, "a", encoding="utf-8") as f:
                f.write(json.dumps({"sms_id": s["sms_id"], "modele": name, "tentative": t + 1, "raison": reason,
                                    "texte": text or r.text[:300], "date": now_iso()}, ensure_ascii=False) + "\n")
        return None

    def process(self, s: dict) -> bool:
        prompt = self.prompt_for(s)
        rec = self.attempt_with(s["modele_prevu"], s, prompt)
        if rec is None and self.fallback and self.fallback != s["modele_prevu"]:
            rec = self.attempt_with(self.fallback, s, prompt)
        if rec is None:
            return False
        with self.lock, open(self.accepted_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.done.add(s["sms_id"])
        return True


def write_xlsx(df: pd.DataFrame, path, text_col: str) -> None:
    """Excel table: one column per field, Darija text right-to-left and wrapped, filters, frozen header."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="sms")
        ws = xw.sheets["sms"]
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        head = PatternFill("solid", fgColor="0B5D3B")
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), head
            c.alignment = Alignment(vertical="center", wrap_text=True)
        for i, col in enumerate(df.columns, start=1):
            letter = get_column_letter(i)
            if col == text_col:
                ws.column_dimensions[letter].width = 70
                for c in ws[letter][1:]:
                    c.alignment = Alignment(horizontal="right", vertical="top", wrap_text=True, readingOrder=2)
                    c.font = Font(name="Arial", size=12)
            else:
                longest = max([len(str(col))] + [len(str(x)) for x in df[col].head(200)])
                ws.column_dimensions[letter].width = min(max(10, longest + 2), 40)
                for c in ws[letter][1:]:
                    c.alignment = Alignment(vertical="top", wrap_text=longest > 40)


def export(cfg: dict) -> None:
    v = cfg["dataset_version"]
    out = p(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    src = work_dir(cfg) / f"ham_{v}.jsonl"
    for ext in ("json", "csv", "xlsx"):  # an older export of this batch at the top of data/generated
        old = p("data/generated") / f"ham_{v}.{ext}"
        if old.exists() and old.parent.resolve() != out.resolve():
            old.unlink()
    if not src.exists():
        raise SystemExit("Nothing generated yet.")
    recs = sorted((json.loads(l) for l in open(src, encoding="utf-8")), key=lambda r: r["sms_id"])
    for r in recs:  # rows written before a review column existed get it empty
        for f in REVIEW_FIELDS:
            r.setdefault(f, "")
    en = cfg.get("language") == "en"
    if en:
        recs = [to_english(r) for r in recs]
    script_col, model_col = ("script", "model") if en else ("ecriture", "modele")
    (out / f"ham_{v}.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    text_col = "text" if en else "texte_original"
    for r in recs:  # one SMS = one CSV line: line breaks inside the SMS become spaces
        r[text_col] = " ".join(str(r[text_col]).split())
    df = pd.DataFrame(recs)
    df.to_csv(out / f"ham_{v}.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)
    if cfg.get("xlsx"):
        write_xlsx(df, out / f"ham_{v}.xlsx", text_col=text_col)
    try:
        shown = out.relative_to(p("."))
    except ValueError:
        shown = out
    print(f"\nExported {len(recs)} SMS -> {shown}/ham_{v}.json and .csv")
    print(df[script_col].value_counts().to_string(), "\n")
    shares = df[model_col].value_counts(normalize=True).round(3)
    print(shares.to_string())
    over = shares[shares > cfg["max_share_per_model"]]
    if len(over):
        print(f"\nWARNING: above the {cfg['max_share_per_model']:.0%} cap (CDC 6): {dict(over)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/generation.yaml", help="e.g. config/generation_arabe.yaml")
    ap.add_argument("--version", help="override dataset_version (e.g. one output file per model)")
    ap.add_argument("--model", help="write the REMAINING slots with this model (e.g. a local Ollama model); "
                    "the plan stays frozen, each row records the model that really wrote it")
    ap.add_argument("--fallback", help="override fallback_model; 'none' disables it")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--target", type=int, help="override target (testing)")
    ap.add_argument("--roles", nargs="*", help="override roles with equal shares (testing), e.g. --roles mock")
    a = ap.parse_args()

    cfg = load_yaml(a.config)
    if a.version:
        cfg["dataset_version"] = a.version
    if a.target:
        cfg["target"] = a.target
    if a.export_only:
        return export(cfg)

    roles = cfg["roles"]
    if a.roles:
        roles = [{"model": m, "role": "test", "share": 1 / len(a.roles)} for m in a.roles]
        cfg["fallback_model"] = None
    tot = sum(r["share"] for r in roles)
    for r in roles:
        if r["share"] / tot > cfg["max_share_per_model"] + 1e-9 and len(roles) > 1:
            raise SystemExit(f"{r['model']} share {r['share'] / tot:.0%} exceeds the {cfg['max_share_per_model']:.0%} cap (CDC 6)")

    plan_f = work_dir(cfg) / f"ham_plan_{cfg['dataset_version']}.csv"
    plan_f.parent.mkdir(parents=True, exist_ok=True)
    if plan_f.exists() and not a.target and not a.roles:
        plan = pd.read_csv(plan_f, encoding="utf-8-sig").to_dict("records")
        print(f"Using frozen plan {plan_f.name} ({len(plan)} rows)")
    else:
        plan = build_plan(cfg, roles)
        if not a.target and not a.roles:
            pd.DataFrame(plan).to_csv(plan_f, index=False, encoding="utf-8-sig")
            print(f"Plan frozen -> {plan_f.relative_to(p('.'))}")
    if a.plan_only:
        print(pd.DataFrame(plan)[["modele_prevu", "ecriture"]].value_counts().to_string())
        return

    if a.fallback:
        cfg["fallback_model"] = None if a.fallback.lower() == "none" else a.fallback
    if a.model:  # reassign only what is not generated yet
        done_ids = set()
        acc_f = work_dir(cfg) / f"ham_{cfg['dataset_version']}.jsonl"
        if acc_f.exists():
            done_ids = {json.loads(l)["sms_id"] for l in open(acc_f, encoding="utf-8")}
        for s_ in plan:
            if s_["sms_id"] not in done_ids:
                s_["modele_prevu"], s_["role"] = a.model, "generateur_principal"
        plan = [s_ for s_ in plan if s_["sms_id"] not in done_ids] + [s_ for s_ in plan if s_["sms_id"] in done_ids]
    names = sorted({s["modele_prevu"] for s in plan} | ({cfg["fallback_model"]} if cfg.get("fallback_model") else set()))
    backends = {}
    for c in model_configs(names):
        be = make_backend(c)
        ok, msg = be.available()
        if not ok:
            raise SystemExit(f"Model '{c['name']}' not available: {msg}\nFix it or change the roles in config/generation.yaml.")
        be.version_cached = be.version()
        backends[c["name"]] = be

    gen = Generator(cfg, backends, cfg.get("fallback_model"))
    todo = [s for s in plan if s["sms_id"] not in gen.done]
    print(f"{len(gen.done)} already done, {len(todo)} to generate with {a.workers} worker(s)")
    failed = 0
    ex = ThreadPoolExecutor(max_workers=a.workers)
    try:
        futs = [ex.submit(gen.process, s) for s in todo]
        for f in tqdm(as_completed(futs), total=len(futs), desc="HAM"):
            failed += 0 if f.result() else 1
        ex.shutdown()
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)
        print("\nStopped. Rerun the same command to resume.")
    if failed:
        print(f"{failed} slot(s) failed after retries - rerun to retry them (reasons in data/work/ham_*_rejected.jsonl).")
    export(cfg)


if __name__ == "__main__":
    main()

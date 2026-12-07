"""Run the pilot benchmark (CDC 5.1) and fill outputs/benchmark_runs.csv (CDC annexe B, deliverable L2).

    python -m src.run_benchmark                       # all enabled models, tasks from config/benchmark.yaml
    python -m src.run_benchmark --models qwen3-local atlas-chat-9b-local
    python -m src.run_benchmark --models mock --limit 3   # quick test, no keys needed
    python -m src.run_benchmark --tasks T1

Resumable: rows already in the CSV are skipped, so you can stop (Ctrl+C) and restart.
Same prompt template, same parameters, one attempt per prompt for every model (no per-model tuning).
"""
from __future__ import annotations

import argparse
import json

from tqdm import tqdm

from .backends import make_backend
from .common import append_csv, extract_json, fill, load_json, load_prompt, load_yaml, model_configs, now_iso, p, read_done_ids, short_hash
from .metrics import conformity_issues, darija_score, detect_script, distinct_n, length_ok

FIELDS = [
    # annexe B
    "run_id", "scenario_id", "tache",
    "modele", "version", "fournisseur", "date_generation",
    "temperature", "top_p", "seed", "prompt_version",
    "ecriture", "classe_prevue",
    "texte_original",
    "taux_darija_auto", "distinct_n", "longueur",
    "note_naturalite", "note_coherence", "note_orthographe", "note_registre",
    "decision", "correction", "justification",
    "relecteur_id", "assistance_ia", "cout_usd", "latence_s",
    # extra automatic columns (useful for the report)
    "parse_ok", "ecriture_detectee", "ecriture_ok", "longueur_demandee", "longueur_ok",
    "darija_verdict_auto", "conformite_issues", "remarque_modele", "params_effectifs", "erreur",
]


def jobs(scenarios: list[dict], cfg: dict, tasks: list[str], limit: int | None):
    if limit:
        scenarios = [s for s in scenarios if s["classe"] == "HAM"][:limit] + [s for s in scenarios if s["classe"] == "SPAM"][:limit]
    for task in tasks:
        for s in scenarios:
            if task == "T1" and s["classe"] != "HAM":
                continue
            if task == "T2" and s["classe"] != "SPAM":
                continue
            scripts = ["triplet"] if task == "T3" else cfg["ecritures"]
            for ecr in scripts:
                for t in cfg["temperatures"]:
                    yield task, s, ecr, t


def score_single(text: str, ecr: str, longueur: str) -> dict:
    ds = darija_score(text)
    det = detect_script(text)
    return {
        "texte_original": text,
        "taux_darija_auto": ds["score"],
        "darija_verdict_auto": ds["is_darija"],
        "distinct_n": distinct_n(text, 2),
        "longueur": len(text),
        "ecriture_detectee": det,
        "ecriture_ok": det == ecr,
        "longueur_ok": length_ok(text, longueur),
        "conformite_issues": "|".join(conformity_issues(text)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--limit", type=int, help="only N HAM + N SPAM scenarios (testing)")
    a = ap.parse_args()

    cfg = load_yaml("config/benchmark.yaml")
    tasks = a.tasks or cfg["tasks"]
    scenarios = load_json(cfg["scenarios_file"])["scenarios"]
    out_csv = p(cfg["output_csv"])
    raw_dir = p(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = read_done_ids(out_csv, "run_id")

    for mcfg in model_configs(a.models):
        backend = make_backend(mcfg)
        ok, msg = backend.available()
        if not ok:
            print(f"[skip] {mcfg['name']}: {msg}")
            continue
        version = backend.version()
        todo = [j for j in jobs(scenarios, cfg, tasks, a.limit)]
        print(f"\n== {mcfg['name']} ({version}) : {len(todo)} prompts")
        for i, (task, s, ecr, temp) in enumerate(tqdm(todo, desc=mcfg["name"])):
            run_id = f"{mcfg['name']}|{task}|{s['scenario_id']}|{ecr}|t{temp}"
            if run_id in done:
                continue
            seed = cfg["base_seed"] + int(short_hash(run_id, 6), 16) % 100_000
            values = {**s, "classe": s["classe"], "ecriture": ecr}
            prompt = fill(load_prompt(task, cfg["prompt_version"]), values)
            r = backend.generate(prompt, temp, cfg["top_p"], seed, cfg["max_tokens"])
            obj, parsed = extract_json(r.text)

            base = {
                "run_id": run_id, "scenario_id": s["scenario_id"], "tache": task,
                "modele": mcfg["name"], "version": version, "fournisseur": mcfg.get("provider", ""),
                "date_generation": now_iso(), "temperature": temp, "top_p": cfg["top_p"], "seed": seed,
                "prompt_version": f"{'T3' if task == 'T3' else 'T1T2'}_{cfg['prompt_version']}",
                "ecriture": ecr, "classe_prevue": s["classe"], "assistance_ia": True,
                "cout_usd": r.cost_usd, "latence_s": r.latency_s, "parse_ok": parsed,
                "longueur_demandee": s["longueur"], "params_effectifs": json.dumps(r.params_used, ensure_ascii=False),
                "erreur": r.error or "",
            }
            if task == "T3":
                trip = {k: (obj or {}).get(k, "") for k in ("arabe", "arabizi", "mixte")}
                per = {k: score_single(v, k, s["longueur"]) for k, v in trip.items()}
                row = {
                    **base,
                    "texte_original": json.dumps(trip, ensure_ascii=False) if parsed else r.text,
                    "taux_darija_auto": _mean([per[k]["taux_darija_auto"] for k in per]),
                    "darija_verdict_auto": all(per[k]["darija_verdict_auto"] for k in per) if parsed else None,
                    "distinct_n": _mean([per[k]["distinct_n"] for k in per]),
                    "longueur": sum(per[k]["longueur"] for k in per),
                    "ecriture_detectee": "|".join(per[k]["ecriture_detectee"] for k in per),
                    "ecriture_ok": parsed and all(per[k]["ecriture_ok"] for k in per),
                    "longueur_ok": parsed and all(per[k]["longueur_ok"] for k in per),
                    "conformite_issues": "|".join(sorted({i for k in per for i in per[k]["conformite_issues"].split("|") if i})),
                    "remarque_modele": (obj or {}).get("remarque", ""),
                }
            else:
                text = (obj or {}).get("texte", "") if parsed else r.text
                row = {**base, **score_single(str(text), ecr, s["longueur"]), "remarque_modele": (obj or {}).get("remarque", "")}
                if not parsed:
                    row["ecriture_ok"] = False

            append_csv(out_csv, row, FIELDS)
            with open(raw_dir / f"{mcfg['name']}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": run_id, "prompt": prompt, "raw": r.text, "error": r.error}, ensure_ascii=False) + "\n")

    print(f"\nDone -> {out_csv.relative_to(p('.'))}. Next: python -m src.score  (auto metrics) then python -m src.make_review_sheet")


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(sum(xs) / len(xs), 4) if xs else None


if __name__ == "__main__":
    main()

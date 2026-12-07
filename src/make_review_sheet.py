"""Blind human-review sheets (CDC 5.1 + 5.4, deliverable L3).

    python -m src.make_review_sheet

Creates:
  review/review_sheet_A.xlsx   - reviewer A: 100 random SMS per model (T1/T2) + triplets (T3), shuffled, no model names
  review/review_sheet_B.xlsx   - reviewer B: the 20 % double-review subset (for inter-rater agreement)
  review/_key_DO_NOT_OPEN.csv  - review_id -> run_id / model  (keep it away from reviewers!)

Reviewers fill: note_* (1-5), darija_ok (oui/non), fraude (oui/non), decision
(ACCEPTER / CORRIGER / REJETER / INCERTAIN), correction, justification, relecteur_id.
Triplets (T3) also get note_equivalence (1-5): same meaning and intent across the 3 versions?
"""
from __future__ import annotations

import pandas as pd

from .common import load_json, load_yaml, p

HUMAN_COLS = ["note_naturalite", "note_coherence", "note_orthographe", "note_registre",
              "note_equivalence", "darija_ok", "fraude", "decision", "correction", "justification", "relecteur_id"]


def main():
    cfg = load_yaml("config/benchmark.yaml")
    runs = pd.read_csv(p(cfg["output_csv"]), encoding="utf-8-sig")
    runs = runs[runs["parse_ok"] == True]  # noqa: E712
    scen = {s["scenario_id"]: s for s in load_json(cfg["scenarios_file"])["scenarios"]}

    parts = []
    for model, g in runs.groupby("modele"):
        single = g[g["tache"].isin(["T1", "T2"])]
        parts.append(single.sample(n=min(cfg["review_per_model"], len(single)), random_state=cfg["base_seed"]))
        trip = g[g["tache"] == "T3"]
        parts.append(trip.sample(n=min(20, len(trip)), random_state=cfg["base_seed"]))
    if not parts:
        raise SystemExit("No parsed outputs yet - run python -m src.run_benchmark first.")
    sample = pd.concat(parts).sample(frac=1, random_state=cfg["base_seed"]).reset_index(drop=True)
    sample["review_id"] = [f"R{i + 1:04d}" for i in range(len(sample))]

    sheet = pd.DataFrame({
        "review_id": sample["review_id"],
        "tache": sample["tache"],
        "classe_prevue": sample["classe_prevue"],
        "ecriture_demandee": sample["ecriture"],
        "situation": sample["scenario_id"].map(lambda x: scen.get(x, {}).get("situation", "")),
        "contexte": sample["scenario_id"].map(lambda x: scen.get(x, {}).get("contexte", "")),
        "registre_demande": sample["scenario_id"].map(lambda x: scen.get(x, {}).get("registre", "")),
        "texte": sample["texte_original"],
    })
    for c in HUMAN_COLS:
        sheet[c] = ""

    double = sheet.sample(frac=cfg["double_review_share"], random_state=cfg["base_seed"] + 1)
    out = p("review")
    out.mkdir(exist_ok=True)
    sheet.to_excel(out / "review_sheet_A.xlsx", index=False)
    double.sort_values("review_id").to_excel(out / "review_sheet_B.xlsx", index=False)
    sample[["review_id", "run_id", "modele"]].assign(double=sample["review_id"].isin(double["review_id"])) \
        .to_csv(out / "_key_DO_NOT_OPEN.csv", index=False, encoding="utf-8-sig")
    print(f"A: {len(sheet)} items, B: {len(double)} items -> review/. Fill them, then run: python -m src.score")


if __name__ == "__main__":
    main()

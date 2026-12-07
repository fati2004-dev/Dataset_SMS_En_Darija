"""Build the 40 pilot scenario cards (CDC 5.1, deliverable L1) from the catalogs.

    python -m src.build_scenarios            # writes data/scenarios/pilot_scenarios.json
    python -m src.build_scenarios --ham 28 --spam 12

Edit the resulting JSON by hand afterwards if you want: it is YOUR frozen L1 file.
"""
from __future__ import annotations

import argparse
import json
import random

from .common import load_json, p

REGISTRES = ["familier", "neutre", "formel"]
LONGUEURS = ["courte", "moyenne", "longue"]


def cards(catalog: dict, n: int, classe: str, rnd: random.Random, villes: list[str], start: int) -> list[dict]:
    pool = [(fam, s, d["expediteurs"]) for fam, d in catalog["familles"].items() for s in d["situations"]]
    rnd.shuffle(pool)
    # round-robin over families so every family is represented
    by_fam: dict[str, list] = {}
    for item in pool:
        by_fam.setdefault(item[0], []).append(item)
    ordered, i = [], 0
    while len(ordered) < n and any(by_fam.values()):
        fam = list(by_fam)[i % len(by_fam)]
        if by_fam[fam]:
            ordered.append(by_fam[fam].pop())
        i += 1
    out = []
    for k, (fam, sit, senders) in enumerate(ordered[:n]):
        sender = rnd.choice(senders)
        ville = rnd.choice(villes)
        consent = (
            "oui - le destinataire est client/abonné et a accepté de recevoir des offres (fictif)"
            if classe == "SPAM"
            else "sans objet (message attendu par le destinataire)"
        )
        out.append(
            {
                "scenario_id": f"SC{start + k:03d}",
                "classe": classe,
                "famille": fam,
                "situation": sit,
                "contexte": f"expéditeur : {sender} ; ville : {ville}",
                "consentement": consent,
                "registre": "neutre" if classe == "SPAM" else REGISTRES[k % 3],
                "longueur": LONGUEURS[k % 3],
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham", type=int, default=28)
    ap.add_argument("--spam", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    ham = load_json("data/scenarios/ham_catalog.json")
    spam = load_json("data/scenarios/spam_catalog.json")
    villes = ham["villes"]
    scen = cards(ham, a.ham, "HAM", rnd, villes, 1) + cards(spam, a.spam, "SPAM", rnd, villes, a.ham + 1)
    out = p("data/scenarios/pilot_scenarios.json")
    out.write_text(json.dumps({"version": "v1", "scenarios": scen}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(scen)} scenarios -> {out.relative_to(p('.'))}")


if __name__ == "__main__":
    main()

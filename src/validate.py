"""Release checks + SHA-256 checksums (same spirit as VISH-DARIJA-TTS final_release_validation.py).

    python -m src.validate

Checks data/generated/ham_v1.json and writes:
    reports/validation_ham_v1.md
    data/generated/checksums_sha256.txt
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from .common import load_yaml, p
from .metrics import near_duplicate_rate

REQUIRED = ["sms_id", "classe_prevue", "texte_original", "ecriture", "famille", "situation", "modele", "version",
            "fournisseur", "date_generation", "temperature", "seed", "prompt_version", "assistance_ia", "statut_revue"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/generation.yaml", help="e.g. config/generation_arabe.yaml")
    cfg = load_yaml(ap.parse_args().config)
    v = cfg["dataset_version"]
    out = p(cfg["out_dir"])
    recs = json.loads((out / f"ham_{v}.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(recs)
    checks = []

    def add(name, ok, detail=""):
        checks.append((name, "PASSED" if ok else "FAILED", detail))

    add("Nombre de SMS", len(df) == cfg["target"], f"{len(df)} / {cfg['target']}")
    missing = [c for c in REQUIRED if c not in df.columns]
    add("Champs obligatoires", not missing, ", ".join(missing))
    add("Identifiants uniques", df["sms_id"].is_unique)
    add("Aucun texte vide", (df["texte_original"].str.strip() != "").all())
    exact_dup = df["texte_original"].str.strip().str.lower().duplicated().sum()
    add("Aucun doublon exact", exact_dup == 0, f"{exact_dup} doublon(s)")
    add("Classe = HAM partout", (df["classe_prevue"] == "HAM").all())
    add("Écriture détectée = écriture demandée", (df["ecriture_detectee"] == df["ecriture"]).all())
    add("Indicateur assistance IA présent", df["assistance_ia"].astype(bool).all())
    shares = df["modele"].value_counts(normalize=True)
    add(f"Part max par modèle <= {cfg['max_share_per_model']:.0%} (CDC 6)", shares.max() <= cfg["max_share_per_model"] + 1e-9,
        ", ".join(f"{k}: {x:.1%}" for k, x in shares.items()))
    nd = {fam: near_duplicate_rate(g["texte_original"].tolist(), cfg["near_duplicate_threshold"]) for fam, g in df.groupby("famille")}
    add("Quasi-doublons par famille = 0", max(nd.values()) == 0, f"max {max(nd.values()):.2%}")

    files = [out / f"ham_{v}.json", out / f"ham_{v}.csv", p(cfg.get("work_dir", "data/work")) / f"ham_plan_{v}.csv"]
    with open(out / "checksums_sha256.txt", "w", encoding="utf-8") as f:
        for fp in files:
            if fp.exists():
                f.write(f"{sha256(fp)}  {fp.name}\n")
    add("Checksums SHA-256", True, "checksums_sha256.txt")

    lines = [f"# Validation - HAM {v}", "", "| Contrôle | Résultat | Détail |", "|---|---|---|",
             *[f"| {a} | {b} | {c} |" for a, b, c in checks], "",
             "## Répartition", "",
             "### Écriture", df["ecriture"].value_counts().to_markdown(), "",
             "### Famille", df["famille"].value_counts().to_markdown(), "",
             "### Registre", df["registre"].value_counts().to_markdown(), "",
             "### Modèle", df["modele"].value_counts().to_markdown(), "",
             "### Longueur (caractères)", df["longueur"].describe().round(1).to_markdown(), ""]
    p("reports").mkdir(exist_ok=True)
    (p("reports") / f"validation_ham_{v}.md").write_text("\n".join(lines), encoding="utf-8")
    for a, b, c in checks:
        print(f"[{b}] {a} {('- ' + c) if c else ''}")
    print(f"\n-> reports/validation_ham_{v}.md")


if __name__ == "__main__":
    main()

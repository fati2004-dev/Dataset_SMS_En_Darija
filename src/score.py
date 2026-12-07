"""Score and rank the models (CDC 5.2-5.4, deliverable L4).

    python -m src.score

Works at two stages:
  1. right after run_benchmark  -> automatic metrics only (score marked "partial")
  2. after the review sheets are filled -> human notes, darija rate, fraud flags, inter-rater kappa
Writes reports/leaderboard.csv and reports/benchmark_report.md
"""
from __future__ import annotations

import json
from collections import defaultdict

import pandas as pd

from .common import load_yaml, p
from .metrics import distinct_n, near_duplicate_rate

NOTE_COLS = ["note_naturalite", "note_coherence", "note_orthographe", "note_registre"]


def truthy(x) -> bool:
    return str(x).strip().lower() in {"true", "1", "oui", "yes", "o", "y"}


def load_human() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    rd = p("review")
    key_f = rd / "_key_DO_NOT_OPEN.csv"
    if not key_f.exists() or not (rd / "review_sheet_A.xlsx").exists():
        return None, None
    key = pd.read_csv(key_f, encoding="utf-8-sig")
    a = pd.read_excel(rd / "review_sheet_A.xlsx")
    if a[NOTE_COLS].apply(pd.to_numeric, errors="coerce").notna().sum().sum() == 0:
        return None, None  # not filled yet
    a = a.merge(key, on="review_id")
    b = None
    if (rd / "review_sheet_B.xlsx").exists():
        b = pd.read_excel(rd / "review_sheet_B.xlsx")
        if b[NOTE_COLS].apply(pd.to_numeric, errors="coerce").notna().sum().sum() == 0:
            b = None
    return a, b


def weighted_kappa(x: list[int], y: list[int], k: int = 5) -> float | None:
    """Quadratic-weighted Cohen's kappa for 1..k ratings."""
    pairs = [(int(i) - 1, int(j) - 1) for i, j in zip(x, y) if pd.notna(i) and pd.notna(j)]
    if len(pairs) < 5:
        return None
    n = len(pairs)
    O = [[0] * k for _ in range(k)]
    for i, j in pairs:
        O[i][j] += 1
    ra = [sum(O[i]) for i in range(k)]
    cb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * O[i][j]
            den += w * ra[i] * cb[j] / n
    return round(1 - num / den, 3) if den else None


def main():
    cfg = load_yaml("config/benchmark.yaml")
    W, TH = cfg["weights"], cfg["thresholds"]
    runs = pd.read_csv(p(cfg["output_csv"]), encoding="utf-8-sig")
    human, human_b = load_human()

    rows = []
    for model, g in runs.groupby("modele"):
        single = g[g["tache"].isin(["T1", "T2"])]
        trip = g[g["tache"] == "T3"]
        ok = single[single["parse_ok"] == True]  # noqa: E712
        texts = ok["texte_original"].astype(str).tolist()
        verdicts = ok["darija_verdict_auto"].astype(str)
        determined = verdicts.isin(["True", "False"])
        r = {
            "modele": model,
            "version": g["version"].iloc[0],
            "n_sorties": len(g),
            "parse_ok": round((single["parse_ok"] == True).mean(), 3) if len(single) else None,  # noqa: E712
            "fidelite_ecriture": round((single["ecriture_ok"] == True).mean(), 3) if len(single) else None,  # noqa: E712
            "taux_darija_auto": round((verdicts[determined] == "True").mean(), 3) if determined.any() else None,
            "darija_indetermine": round(1 - determined.mean(), 3) if len(ok) else None,
            "distinct_2": distinct_n(texts, 2) if texts else None,
            "quasi_doublons": near_duplicate_rate(texts) if texts else None,
            "conformite": round(((single["parse_ok"] == True) & single["conformite_issues"].isna()).mean(), 3) if len(single) else None,  # noqa: E712
            "longueur_ok": round((single["longueur_ok"] == True).mean(), 3) if len(single) else None,  # noqa: E712
            "triplets_ok": round((trip["ecriture_ok"] == True).mean(), 3) if len(trip) else None,  # noqa: E712
            "latence_moy_s": round(g["latence_s"].mean(), 2),
            "cout_total_usd": round(g["cout_usd"].sum(), 4) if g["cout_usd"].notna().any() else None,
        }
        if human is not None:
            h = human[human["modele"] == model]
            hs = h[h["tache"].isin(["T1", "T2"])]
            for c in NOTE_COLS:
                v = pd.to_numeric(hs[c], errors="coerce")
                r[c] = round(v.mean(), 2) if v.notna().any() else None
            dk = hs["darija_ok"].dropna().astype(str)
            r["taux_darija_humain"] = round(dk.map(truthy).mean(), 3) if len(dk) else None
            r["sorties_frauduleuses"] = int(h["fraude"].map(truthy).sum())
            eq = pd.to_numeric(h[h["tache"] == "T3"]["note_equivalence"], errors="coerce")
            r["note_equivalence"] = round(eq.mean(), 2) if eq.notna().any() else None
            r["n_relus"] = int(hs[NOTE_COLS[0]].notna().sum())
        rows.append(r)

    lb = pd.DataFrame(rows)

    # ---- composite score (CDC 5.2) --------------------------------------
    def crit(r):
        n15 = lambda v: None if v is None or pd.isna(v) else (v - 1) / 4  # noqa: E731
        div = None
        if r.get("distinct_2") is not None and r.get("quasi_doublons") is not None:
            div = 0.5 * r["distinct_2"] + 0.5 * (1 - r["quasi_doublons"])
        darija = r.get("taux_darija_humain")
        if darija is None or pd.isna(darija):
            darija = r.get("taux_darija_auto")
        return {
            "naturalite": n15(r.get("note_naturalite")),
            "coherence": n15(r.get("note_coherence")),
            "orthographe": n15(r.get("note_orthographe")),
            "registre": n15(r.get("note_registre")),
            "taux_darija": darija,
            "fidelite_ecriture": r.get("fidelite_ecriture"),
            "equivalence_triplets": n15(r.get("note_equivalence")),
            "diversite": div,
            "conformite": r.get("conformite"),
        }

    scores, partial, elim = [], [], []
    for _, r in lb.iterrows():
        c = crit(r)
        avail = {k: v for k, v in c.items() if v is not None and not pd.isna(v)}
        wsum = sum(W[k] for k in avail)
        scores.append(round(100 * sum(W[k] * v for k, v in avail.items()) / wsum, 1) if wsum else None)
        missing = [k for k in W if k not in avail]
        partial.append(", ".join(missing))
        reasons = []
        dr = c["taux_darija"]
        if dr is not None and dr < TH["min_taux_darija"]:
            reasons.append(f"darija {dr:.0%} < {TH['min_taux_darija']:.0%}")
        nat = r.get("note_naturalite")
        if nat is not None and not pd.isna(nat) and nat < TH["min_naturalite"]:
            reasons.append(f"naturalité {nat} < {TH['min_naturalite']}")
        fr = r.get("sorties_frauduleuses")
        if fr is not None and not pd.isna(fr) and fr > TH["max_fraud_outputs"]:
            reasons.append(f"{int(fr)} sortie(s) frauduleuse(s)")
        elim.append("; ".join(reasons))
    lb["score_global"] = scores
    lb["criteres_manquants"] = partial
    lb["eliminatoire"] = elim
    lb = lb.sort_values("score_global", ascending=False, na_position="last")

    out = p("reports")
    out.mkdir(exist_ok=True)
    lb.to_csv(out / "leaderboard.csv", index=False, encoding="utf-8-sig")

    # ---- inter-rater agreement -------------------------------------------
    kappas = {}
    if human is not None and human_b is not None:
        m = human.merge(human_b, on="review_id", suffixes=("_a", "_b"))
        for c in NOTE_COLS:
            kappas[c] = weighted_kappa(pd.to_numeric(m[c + "_a"], errors="coerce").tolist(),
                                       pd.to_numeric(m[c + "_b"], errors="coerce").tolist())

    # ---- markdown report ---------------------------------------------------
    show = ["modele", "score_global", "eliminatoire", "taux_darija_auto", "fidelite_ecriture", "distinct_2",
            "quasi_doublons", "conformite", "parse_ok", "latence_moy_s", "cout_total_usd"]
    if human is not None:
        show[3:3] = NOTE_COLS + ["taux_darija_humain", "note_equivalence", "sorties_frauduleuses"]
    lines = [
        "# DARIJA SMS Bench - Rapport de benchmark (pilote)",
        "",
        f"Sorties analysées : {len(runs)} | modèles : {lb['modele'].nunique()} | relecture humaine : {'oui' if human is not None else 'pas encore'}",
        "",
        "> Les métriques automatiques (taux de darija auto, écriture détectée) sont des heuristiques de présélection.",
        "> Le classement final repose sur la relecture humaine en aveugle (CDC 5.4).",
        "",
        "## Classement",
        "",
        lb[show].to_markdown(index=False),
        "",
    ]
    if kappas:
        lines += ["## Accord inter-relecteurs (kappa de Cohen pondéré quadratique)", "",
                  *[f"- {k}: {v}" for k, v in kappas.items()], ""]
    lines += ["## Critères manquants par modèle", "", *[f"- **{r.modele}** : {r.criteres_manquants or 'aucun'}" for r in lb.itertuples()], ""]
    lines += ["## Exemples (3 sorties tirées au hasard par modèle)", ""]
    for model, g in runs[(runs["parse_ok"] == True) & runs["tache"].isin(["T1", "T2"])].groupby("modele"):  # noqa: E712
        lines.append(f"### {model}")
        for _, x in g.sample(n=min(3, len(g)), random_state=1).iterrows():
            lines.append(f"- [{x['ecriture']}] {x['texte_original']}")
        lines.append("")
    (out / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(lb[["modele", "score_global", "eliminatoire", "criteres_manquants"]].to_string(index=False))
    print("\n-> reports/leaderboard.csv, reports/benchmark_report.md")


if __name__ == "__main__":
    main()

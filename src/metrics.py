"""Automatic metrics (CDC 5.2). They PRE-SCREEN; human review decides.

- detect_script     : arabe / arabizi / mixte / autre  (fidelité à l'écriture)
- darija_score      : lexical heuristic Darija vs Modern Standard Arabic (taux de darija, auto)
- distinct_n        : diversity (Distinct-n)
- near_duplicate    : char 4-gram Jaccard
- conformity_issues : links, phone numbers, e-mails (CDC constraints)
"""
from __future__ import annotations

import re
from collections import Counter

ARABIC = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[A-Za-zÀ-ÿ]")
WORD = re.compile(r"[\w']+", re.UNICODE)

# Frequent Darija function words / markers (Arabic script)
DARIJA_AR = set("""
ديال ديالي ديالك ديالو ديالها ديالنا ديالكم واش شنو اشنو آش كيفاش بزاف دابا غادي غا راه راك راني راها ماشي علاش
فين فاين صافي واخا مزيان مزيانة خويا ختي بغيت بغينا كاين كاينة عافاك سمحلي بسلامة هاد هادي هادو شي والو
نتلاقاو دغيا زعما حيت مللي فوقاش شحال بلاصة كنتسناك كنبغيك تبارك الله لاباس بخير نشوفك سير جيب
""".split())

# Frequent Darija markers (arabizi / Latin)
DARIJA_LA = set("""
dyal dial diali dialk dyali dyalk wach wech chno chnou achno ach kifach kifash bzaf bezzaf bzzaf daba ghadi gha
rah rak rani raha machi 3lach fin fen safi wakha waxa mzyan mezyan mzyana khoya khouya khti bghit bghina kayn kayna
3afak smahli sm7li bslama had hadi hadou chi walo ntla9aw dghya z3ma 7it mli fo9ach ch7al blasa labas bikhir
nchofk nchoufek sir jib kantsnak kanbghik tbarkellah ana nta nti ntouma 7na hna tma lyoum ghda lbare7
""".split())

# Markers typical of Modern Standard Arabic (fus'ha) that Darija SMS rarely uses
MSA_AR = set("""
سوف الذي التي الذين اللذين لماذا ماذا ليس ليست لقد أيضا أيضاً هل حيث يجب نود إننا لكي لدينا لديك لديكم هذا هذه ذلك
تلك الآن جدا جداً إلى عليكم نرجو يرجى نحيطكم سيتم تم إن
""".split())

FRENCH_COMMON = set("""
le la les de des du un une et est pour avec vous nous je tu il elle que qui pas plus sur dans au aux ce cette merci
bonjour demain rendez-vous rdv ok svp
""".split())

LINK = re.compile(r"(https?://|www\.|\b[\w-]+\.(com|ma|net|org|io|ly)\b)", re.I)
PHONE = re.compile(r"(\+?212|\b0)[\s.-]?[5-7](?:[\s.-]?\d){8}\b")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")


def tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def detect_script(text: str) -> str:
    ar = len(ARABIC.findall(text or ""))
    la = len(LATIN.findall(text or ""))
    total = ar + la
    if total == 0:
        return "autre"
    ar_share = ar / total
    if ar_share >= 0.95:
        return "arabe"
    if ar_share <= 0.05:
        return "arabizi"
    return "mixte"


def darija_score(text: str) -> dict:
    """Return hits and a verdict: True (darija), False (MSA or French-only), None (undetermined)."""
    toks = tokens(text)
    # strip Arabic proclitics و / ف / ب for matching ("وديال" -> "ديال")
    norm = [t[1:] if len(t) > 3 and t[0] in "وفب" and ARABIC.match(t) else t for t in toks]
    d = sum(1 for t in norm if t in DARIJA_AR or t in DARIJA_LA)
    m = sum(1 for t in norm if t in MSA_AR)
    fr = sum(1 for t in toks if t in FRENCH_COMMON)
    # arabizi digits inside words (3, 7, 9, 5, 2) are a strong Darija signal
    d += sum(1 for t in toks if LATIN.search(t) and re.search(r"[a-z][23579]|[23579][a-z]", t))
    if d == 0 and m == 0:
        verdict = False if fr >= 3 else None
    else:
        verdict = d >= m
    score = round(d / (d + m), 3) if (d + m) else None
    return {"darija_hits": d, "msa_hits": m, "french_hits": fr, "score": score, "is_darija": verdict}


def ngrams(toks: list[str], n: int) -> list[tuple]:
    return [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def distinct_n(texts: list[str] | str, n: int = 2) -> float:
    if isinstance(texts, str):
        texts = [texts]
    grams = [g for t in texts for g in ngrams(tokens(t), n)]
    return round(len(set(grams)) / len(grams), 4) if grams else 0.0


def char_shingles(text: str, k: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", (text or "").lower()).strip()
    return {t[i : i + k] for i in range(max(len(t) - k + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def near_duplicate_rate(texts: list[str], threshold: float = 0.8) -> float:
    sh = [char_shingles(t) for t in texts]
    dup = 0
    for i in range(len(sh)):
        if any(jaccard(sh[i], sh[j]) >= threshold for j in range(i)):
            dup += 1
    return round(dup / len(texts), 4) if texts else 0.0


def conformity_issues(text: str) -> list[str]:
    issues = []
    if LINK.search(text or ""):
        issues.append("lien")
    if PHONE.search(text or ""):
        issues.append("numero")
    if EMAIL.search(text or ""):
        issues.append("email")
    if not (text or "").strip():
        issues.append("vide")
    return issues


LENGTH_BANDS = {"courte": (1, 60), "moyenne": (60, 160), "longue": (160, 300)}


def length_ok(text: str, band: str, tolerance: float = 0.25) -> bool:
    lo, hi = LENGTH_BANDS.get(band, (1, 10_000))
    n = len(text or "")
    return lo * (1 - tolerance) <= n <= hi * (1 + tolerance)


def punctuation_profile(texts: list[str]) -> dict:
    c = Counter(ch for t in texts for ch in t if ch in "!?.,…:;")
    return dict(c.most_common())

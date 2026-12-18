# DARIJA SMS Bench — LLM benchmark + HAM generation

This is a project folder you open in VS Code. It does two things, in this order, following your
*Cahier des charges – Benchmark des LLM* (CDC):

1. **Pilot benchmark.** The same prompt is sent to every model (Ollama, Hugging Face, Gemini, Claude, GPT…),
   using 40 scenarios × 3 scripts × 3 temperatures. Every output is scored. You do a blind human review,
   and the models get ranked.
2. **Production.** The winning models (each with a role) generate the **first 4,000 HAM SMS**, delivered as
   **JSON + CSV** with full provenance, the way the VISH-DARIJA-TTS release did it.

> The SMS are fictitious and are never sent. SMISHING is **never** generated (CDC 3). This repo only generates HAM
> (plus ordinary SPAM for pilot task T2).

---

## What each thing you mentioned actually is

| Name | What it physically is | Role here |
|---|---|---|
| **VS Code** | A code editor (a program on your PC) | The place where you open this folder and run the scripts |
| **Cursor** | Another code editor (a fork of VS Code with AI built in). **Not a model** | Optional. Use it instead of VS Code if you like; it can't be benchmarked |
| **Ollama** | A program that downloads LLMs and runs them **on your own computer** (free, offline) | Runs Qwen, Gemma, Llama and **Atlas-Chat** locally |
| **Hugging Face** | A website that hosts models (files you download), plus an API | Hosts Atlas-Chat, GemMaroc, DarijaBERT… |
| **Gemini / Claude / GPT** | Models running on Google / Anthropic / OpenAI servers, used through an API key | Proprietary candidates (CDC 4.1) |
| **Atlas-Chat** (MBZUAI-Paris, 2B/9B/27B) | A chat LLM fine-tuned for Darija from Gemma 2 | Darija specialist (CDC 4.3). The key candidate |
| **DarijaBERT** (SI2M-Lab) | An *encoder* model: it reads text and turns it into vectors. **It cannot write SMS** | Not a generator. Useful later for T6 (spam detection baseline) |
| **Darija-LM** (Duino) | A tiny base model (~20M params) trained on Wikipedia, no chat ability | Not a serious candidate for writing SMS |
| **Al-Atlas LLMs** (BounharAbdelaziz) | Small Darija *base* models (0.5B–9B) | Optional. Base models follow instructions poorly |
| **Darija Chatbot Arena** (AtlasIA) | A leaderboard website where humans vote on Darija answers | Use it to **pre-select** models (CDC 4.3: scores pre-select, they never decide) |

---

## Folder map

```
config/models.yaml        <- list of models (turn on/off with enabled: true/false)
config/benchmark.yaml     <- pilot protocol: temperatures, weights, thresholds (CDC 5)
config/generation.yaml    <- 4000 HAM run: script split, roles/shares, 40 % cap (CDC 6)
prompts/T1T2_v1.txt       <- frozen prompt (CDC annex A)
prompts/T3_v1.txt         <- triplet prompt (arabe / arabizi / mixte)
data/scenarios/           <- ham_catalog.json (13 families, 77 situations), spam_catalog.json, pilot_scenarios.json (L1)
src/                      <- all scripts (run with python -m src.<name>)
outputs/benchmark_runs.csv<- one row per output, CDC annex B schema (L2)
review/                   <- blind review sheets (L3)
reports/                  <- leaderboard + benchmark report (L4), validation report
data/generated/           <- ham_v1.json, ham_v1.csv, plan, rejected log, checksums
```

---

## Step by step

### Step 0 — Install (once)

1. Install **Python 3.11+**, **VS Code**, and **Ollama** (ollama.com/download).
2. Open this folder in VS Code (*File → Open Folder*). Accept the recommended extensions.
3. Open a terminal in VS Code (*Terminal → New Terminal*):

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

4. Put your keys in `.env`. The free **Gemini** key comes from aistudio.google.com/apikey. An **HF_TOKEN** comes from huggingface.co/settings/tokens.

### Step 1 — Download the local models (Ollama)

```bash
ollama pull qwen3:8b
ollama pull hf.co/QuantFactory/Atlas-Chat-9B-GGUF:Q4_K_M      # Atlas-Chat 9B, ~5.8 GB
# strong PC only (>= 24 GB RAM/VRAM):
# ollama pull BLKWDS/atlas-chat:q4                              # Atlas-Chat 27B, ~17 GB
# ollama pull gemma3:27b
```

Rule of thumb: an 8–9B model needs about 8 GB of RAM, and a 27B model needs about 20 GB. With no GPU it still runs, just slowly.
No good PC? Use the `hf_local` models on **Google Colab or Kaggle** (free GPU): `pip install -r requirements-local.txt`.

### Step 2 — Check what is reachable

```bash
python -m src.check_env --ping
```
For each enabled model this shows `OK` (with the exact version to freeze) or the fix to apply. For Gemini, run
`python -m src.check_env --list-gemini` and copy an exact ID into `config/models.yaml`.

**Freeze the shortlist (CDC 4.4):** 3 proprietary, 3 open generalists, 2–3 Darija specialists. Set `enabled: true` only on those.
The version/digest gets written into every output row automatically.

### Step 3 — Test the pipeline with no keys (30 seconds)

```bash
python -m src.run_benchmark --models mock --limit 2
python -m src.score
```
Then delete `outputs/benchmark_runs.csv` and `outputs/raw/mock.jsonl` before the real run.

### Step 4 — Run the pilot benchmark (CDC 5.1)

```bash
python -m src.build_scenarios      # already done: 28 HAM + 12 SPAM cards. Edit the JSON if you want, then freeze it
python -m src.run_benchmark        # all enabled models
```
Per model you get 252 T1 outputs (HAM) + 108 T2 outputs (SPAM) = 360, which matches the CDC. You also get 120 T3 triplets.
The run can be resumed: stop it with Ctrl+C and launch it again.

### Step 5 — Blind human review (CDC 5.4)

```bash
python -m src.make_review_sheet
```
- `review/review_sheet_A.xlsx` holds 100 SMS + 20 triplets per model, shuffled, with **no model names**.
- `review/review_sheet_B.xlsx` holds the 20 % that a second reviewer scores (for the kappa).
- Score 1–5: naturalité, cohérence, orthographe, registre (+ équivalence for T3). Then fill `darija_ok` (oui/non), `fraude` (oui/non), and `decision`.
- Don't open `_key_DO_NOT_OPEN.csv` until you're done.

### Step 6 — Rank the models

```bash
python -m src.score
```
→ `reports/leaderboard.csv` + `reports/benchmark_report.md`, with the weighted score (CDC 5.2), elimination flags
(darija < 85 %, naturalness < 3, any fraud output), inter-rater kappa, and examples. Before the review you can already
run it on the automatic metrics alone (the score is then marked as partial).

### Step 7 — Assign roles and generate the 4,000 HAM (CDC 6)

Edit `config/generation.yaml → roles` with the pilot winners (primary model ≤ 40 %, 2–3 secondary models including
one Darija specialist, plus a local fallback). Then:

```bash
python -m src.generate_ham --plan-only     # freezes ham_plan_v1.csv: who writes what, in which script
python -m src.generate_ham --workers 2     # resumable; API models can take --workers 4
```
Every SMS is checked automatically: script = the requested one, no link/number/e-mail, not MSA, and no near-duplicate inside its family.
If it fails, the script retries (up to 3×) and then hands the SMS to the fallback model. Every rejection is logged with its reason.

### Step 8 — Validate and package

```bash
python -m src.validate
```
→ `reports/validation_ham_v1.md` (counts, distributions, 40 % cap, duplicates) + `checksums_sha256.txt`.

**Output files:** `data/generated/ham_v1.json` and `ham_v1.csv`. The CSV is saved as UTF-8-BOM, so Excel shows the Arabic correctly.
Each SMS carries: id, scenario, famille, situation, écriture, registre, texte_original, modèle + exact version,
provider, date, temperature, top_p, seed, prompt version, attempt, `assistance_ia=true`, automatic metrics, and
**empty human-review columns** (`statut_revue=a_relire`). The CDC requires a human to review every SMS. The AI never validates.

---

## 100 Darija SMS per model: Gemini 4 Argon, Atlas-Chat 27B, Atlas-Chat 9B

Three separate batches of 100 HAM SMS in Moroccan Darija (Arabic script). They use the same 100 situations
(20 CDC families x 5, `data/scenarios/ham_catalog_cdc20_en.json`), the same English prompt
(`prompts/T1T2_v4.txt`) and the same seed, so the three files can be compared row by row (same `sms_id` number).
Each file is written by one model only (no fallback). JSON and CSV have English columns and values.

| Config | Model | Output |
|---|---|---|
| `config/generation_darija100_gemini.yaml` | Gemini 4 Argon (paid API) | `data/generated/HAM/gemini_4_argon/ham_darija100_gemini.json` / `.csv` |
| `config/generation_darija100_atlas27b.yaml` | Atlas-Chat 27B (Ollama, GPU) | `data/generated/HAM/atlas_chat_27b/ham_darija100_atlas27b.json` / `.csv` |
| `config/generation_darija100_atlas9b.yaml` | Atlas-Chat 9B (Ollama, GPU) | `data/generated/HAM/atlas_chat_9b/ham_darija100_atlas9b.json` / `.csv` |

```bash
git pull
ollama pull hf.co/mradermacher/Atlas-Chat-27B-GGUF:Q4_K_M         # ~16 GB
ollama pull hf.co/QuantFactory/Atlas-Chat-9B-GGUF:Q4_K_M          # ~6 GB
python -m src.check_env --ping
python -m src.generate_ham --config config/generation_darija100_gemini.yaml --workers 3
python -m src.generate_ham --config config/generation_darija100_atlas27b.yaml --workers 2
python -m src.generate_ham --config config/generation_darija100_atlas9b.yaml --workers 2
```

Each run is resumable: run the same command again to finish the SMS that failed.
`data/generated/HAM/` holds the HAM dataset, one folder per model (see `data/generated/HAM/README.md`); `data/generated/SPAM/` is for the SPAM batches. Working files (frozen plan, resumable log, rejected attempts) are in `data/work/`.
An earlier attempt (37 SMS, Gemini 4 Argon, French catalog, prompt v3) is kept in `data/generated/HAM/earlier_batches/`.

---

## How this mirrors the VISH-DARIJA-TTS paper

| VISH-DARIJA-TTS (Data in Brief) | DARIJA SMS Bench (this repo) |
|---|---|
| Scenario authoring (normal / scam themes) | `ham_catalog.json` + frozen plan |
| Dual-script text (Latin + Arabic) | 3 scripts: arabe / arabizi / mixte, balanced |
| `validate_dataset.py`, schema | `validate.py` + automatic checks at generation time |
| Gemini TTS, documented model + config | Benchmark-chosen LLMs, version + parameters per SMS |
| Metadata tables, taxonomies | Columns in `ham_v1.csv` (famille, registre, expéditeur…) |
| Train/val/test splits | To add when the full 30k corpus exists (split by scenario_id to avoid leakage) |
| `compute_checksums.py`, release validation | `validate.py` → checksums + validation report |
| Limitations: synthetic, no perceptual validation | Same: say the text is LLM-assisted and human-reviewed |

**Data Descriptor outline (Scientific Data):** Background & Summary → Methods (scenario design, LLM benchmark =
this pilot, generation with roles, automatic filters, human review, agreement) → Data Records (files and columns) →
Technical Validation (validation report, kappa, darija rate, trivial-classifier check from CDC 5.5, benchmark
leaderboard) → Usage Notes → Code Availability (this repo).

---

## Still to do (not automated here)
- **T4 / T5** tasks (arabizi transcription, LLM pre-review). The judge must come from another model family (CDC 5.4).
- **CDC 5.5** trivial classifier check, once HAM and SPAM both exist at scale.
- **Terms of use table (L5):** for each provider, check that outputs may be published in a research dataset (CDC 5.3).
- The Darija/MSA detector is a lexical heuristic (`src/metrics.py`). Treat it as a pre-filter. The human `darija_ok` column decides.

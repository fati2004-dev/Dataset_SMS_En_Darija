# HAM SMS (legitimate messages) in Moroccan Darija

| Folder | Content |
|---|---|
| `gemini_4_argon/` | 100 HAM SMS written by Gemini 4 Argon (paid API) — `ham_darija100_gemini.json` / `.csv` |
| `atlas_chat_27b/` | 100 HAM SMS written by Atlas-Chat 27B (local GPU) — `ham_darija100_atlas27b.json` / `.csv` |
| `atlas_chat_9b/` | 100 HAM SMS written by Atlas-Chat 9B (local GPU) — `ham_darija100_atlas9b.json` / `.csv` |
| `earlier_batches/` | Earlier runs: `ham_arabe_v1` (first arabic-script batch, French columns) and `ham_darija100_v1` (37 SMS, Gemini 4 Argon) |

The three model folders use the same 100 situations (20 CDC families x 5), the same English prompt and the
same seed, so row N of each file is the same situation written by a different model.
Columns are in English; the Darija SMS itself is in the `text` column (Arabic script).
Working files (frozen plans, resumable logs, rejected attempts) are in `data/work/`.

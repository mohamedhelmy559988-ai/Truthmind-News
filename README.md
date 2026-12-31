# Truth Mind AI — Multi-Source NLP News Verification

Given a **news item** (a factual claim, headline, article text, or article URL), the system returns:

- a verdict (`SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`, or item-level `MOSTLY ACCURATE` / `MOSTLY INACCURATE` / `MIXED` / `UNVERIFIED`),
- an **estimated accuracy score** (0–100%) and verdict confidence,
- ranked evidence sentences with per-sentence NLI scores, and
- the **sources used** (Wikipedia pages, outlet RSS feeds, Google News / GDELT discoveries) with links, publication dates, and aggregator attribution.

All analysis is performed with **NLP techniques only**: tokenization, stopword filtering, keyphrase/entity/date/quantity extraction, abbreviation-safe sentence splitting, TF-IDF retrieval ranking, pretrained DeBERTa-v3 Natural Language Inference, and lexical grounding checks. There are no hand-written fact databases or source-reputation lists. No training or fine-tuning is performed (inference only).

## Files

| File | Purpose |
|---|---|
| `TruthMind_AI_News_Detector.ipynb` | Self-contained Colab/Jupyter notebook (built from `truthmind.py`) with a Gradio interface |
| `truthmind.py` | Standalone CLI and importable Python module |
| `build_notebook.py` | Regenerates the notebook from `truthmind.py` (`python build_notebook.py`) |
| `truth_mind_result.json` | Sample structured output from the demo claim |

The original `TruthMind_AI_project.ipynb` is left unchanged; the new notebook extends its Wikipedia + TF-IDF + DeBERTa NLI pipeline.

## Quick start

### Notebook
Open `TruthMind_AI_News_Detector.ipynb` in Google Colab or Jupyter and run all cells. The last interactive cell launches Gradio; enter a claim, headline, article, or URL and click **Verify news item**.

### Command line
```bash
# Verify a claim / article / URL
python truthmind.py "Albert Einstein was born in 1879."
python truthmind.py "NASA launched Apollo 11 in 1969. Neil Armstrong walked on the Moon."
python truthmind.py --url "https://www.bbc.com/news/..." --json --save result.json

# Dataset + evaluation (uses bundled TruthMind_Dataset.xlsx)
python truthmind.py --show-dataset
python truthmind.py --evaluate --split test
python truthmind.py --compare --split test

# Show NLP preprocessing/representation stages for one example
python truthmind.py --demo-stages "The service was not helpful, and it was NOT delivered on 2024-05-01!"

# Controlled ablation (grounding ON vs OFF, same retrieval)
python truthmind.py --ablation "The boiling point of pure water at standard atmospheric pressure is 50°C."
```

### Python API
```python
import truthmind as tm

result = tm.verify_news_item("The Earth is flat.")
print(result["verdict"], result["accuracy_pct"], result["sources"])
print(tm.format_report(result))
```

## Pipeline summary

1. **Linguistic analysis** of the news item: content keyphrases, proper-name entities, years/quantities, negation, hedging, sensational wording; for articles, NLP checkability scoring selects the most factual sentences.
2. **Evidence acquisition**: live Wikipedia MediaWiki API (merged NLP queries, batched intros + full text of top pages, last revision timestamps), regional outlet RSS feeds, claim-based Google News RSS across country editions, and optional GDELT Doc API. HTTP is used only to obtain raw text.
3. **Preprocessing & ranking**: HTML-to-text extraction, near-duplicate removal, abbreviation-aware sentence splitting, TF-IDF (1–2 grams) cosine similarity + entity/date/quantity cues, a lexical relevance gate, per-outlet diversity cap, and reserved encyclopedic slots.
4. **Stance detection**: batched DeBERTa-v3 NLI (`premise` = evidence sentence, `hypothesis` = claim) plus numeric/negation/entity grounding checks.
5. **Aggregation & accuracy estimate**: relevance-weighted, source-damped stance aggregation modulated by cross-source agreement, diversity, relevance, and coverage. The accuracy score estimates evidential support; inconclusive claims stay near 50%.
6. **Dataset + evaluation**: bundled `TruthMind_Dataset.xlsx` (train/test split, leakage check). Held-out evaluation reports accuracy, macro-F1, and confusion matrix and compares the full system against a lexical-overlap baseline. A controlled ablation toggles grounding ON/OFF on the same retrieved evidence.

## Research incorporated (and how)

- **FEVER evidence-based verification framing** (Thorne et al., 2018) — retrieve evidence, then decide SUPPORTS/REFUTES/NOT ENOUGH INFO: https://fever.ai/resources.html
- **NLI for fact verification** (Nie et al., 2020, ACL) — use an NLI model over (evidence premise, claim hypothesis): https://aclanthology.org/2020.acl-main.441/
- **DeBERTa-v3 NLI cross-encoder** (He et al.) — pretrained NLI model used for stance scoring (no fine-tuning): https://huggingface.co/cross-encoder/nli-deberta-v3-base
- **Sparse lexical retrieval baseline** (TF-IDF/cosine, classic IR) — transparent evidence ranking; lexical grounding added to reduce numeric/polarity NLI errors.

The project uses these as design/research foundations; it does not claim to reproduce the full FEVER benchmark setting.

## Notes and limitations

- The accuracy score is an **evidential heuristic**, not a calibrated probability of truth; always inspect the cited sources.
- TF-IDF can miss paraphrases; NLI can misjudge numbers, dates, units, and nuanced wording.
- Front-page RSS feeds mostly cover recent stories; Google News / GDELT discovery covers older claims; paywalls can block full article text.
- `NOT ENOUGH INFO` means the retrieved evidence was inconclusive, not that the claim is false.
- Optional: set `TRUTHMIND_ENABLE_GDELT=0` to disable GDELT or `TRUTHMIND_NLI_MODEL=<model>` to use another NLI checkpoint.

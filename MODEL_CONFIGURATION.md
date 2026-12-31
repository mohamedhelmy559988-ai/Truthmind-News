# TruthMind News AI — Model Configuration

## Main NLI verifier
- Model: `cross-encoder/nli-deberta-v3-base`
- Input premise: retrieved evidence sentence.
- Input hypothesis: user's claim.
- Maximum sequence length: 256 tokens.
- Inference: `model.eval()`; CUDA when available, otherwise CPU.
- Labels: entailment → `SUPPORTS`; contradiction → `REFUTES`; neutral → `NOT ENOUGH INFO`.
- Use the model's `config.id2label` mapping; do not assume a fixed class-index order.

## Optional BERT claim classifier
- Base model: `bert-base-uncased`
- Role: optional claim-level classifier; it is separate from the DeBERTa evidence-level verifier.
- Recorded balanced FEVER splits: train 15,000 (5,000/class), validation 1,500 (500/class), test 1,500 (500/class).
- Recorded training settings: 3 epochs, learning rate `2e-5`, batch size `16`, weight decay `0.01`, best-model metric macro F1.
- Recorded checkpoint path: `/content/drive/MyDrive/TruthMindAI/training_small/checkpoint-2814`.
- The checkpoint is optional and may not exist for a new user. The main DeBERTa pipeline should still run without it.

### Historical BERT metrics (not end-to-end system metrics)
- Validation accuracy: `0.668`
- Validation macro precision: `0.6704`
- Validation macro recall: `0.6680`
- Validation macro F1: `0.6685`
- Test accuracy: `0.63` on 1,500 examples.
These values describe the previously trained BERT classifier only. Do not present them as the complete retrieval + DeBERTa pipeline's performance.

## Evidence retrieval settings
- Candidate pages: up to `8`
- Extract length: up to `8,000` characters per page
- Ranking: TF-IDF + cosine similarity
- `stop_words = "english"`
- `ngram_range = (1, 2)`
- `sublinear_tf = True`
- `top_k = 12`
- `min_similarity = 0.015`
- Zero-similarity candidates are excluded.
Similarity measures textual relevance, not truth.

## Verdict aggregation
Evidence similarity is squared and normalized to create weights. Weighted NLI scores are aggregated across evidence items.
- Minimum directional score: `0.55`
- Minimum support/refute margin: `0.15`
Return SUPPORTS or REFUTES only when its weighted score reaches 0.55 and exceeds the opposite score by at least 0.15. Otherwise return NOT ENOUGH INFO. If no relevant evidence is retrieved, return NOT ENOUGH INFO.

## Runtime and packages
- Python 3.10+
- Google Colab recommended; GPU (such as T4) recommended.
- Main packages: `torch`, `transformers`, `sentencepiece`, `accelerate`, `requests`, `scikit-learn`, `pandas`, `gradio`.
- Install package versions from the repository's `requirements.txt`.

## Secrets
`SERPER_API_KEY` is optional. Store it in Colab Secrets or an environment variable. Never commit API keys or credentials to GitHub. A key-free fallback is documented in the notebook.

# TruthMind News AI — Dataset and Evidence Search Guide

## 1. FEVER dataset
The project uses the FEVER fact-verification dataset. The notebook's evaluation/data-preparation section downloads:
- Training data: https://fever.ai/download/fever/train.jsonl
- Paper test data: https://fever.ai/download/fever/paper_test.jsonl
- Official dataset page: https://fever.ai/dataset/fever.html

The recorded balanced BERT experiment used:
| Split | Total | Per class |
|---|---:|---:|
| Train | 15,000 | 5,000 |
| Validation | 1,500 | 500 |
| Test | 1,500 | 500 |

Labels: `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`. Do not upload the full dataset to a public repository unless its terms explicitly permit redistribution. Provide download instructions instead.

## 2. How evidence search works
1. Search for pages related to the user's claim.
2. Prefer authoritative primary sources: government agencies, official institutions, intergovernmental organizations, and peer-reviewed scholarly publishers.
3. Fetch source pages or extracts where supported.
4. Split text into candidate passages/sentences; remove duplicates and very short passages.
5. Rank evidence with TF-IDF and cosine similarity.
6. Send each selected evidence sentence (premise) and the user claim (hypothesis) to DeBERTa NLI.

Discovery channels described in the notebook:
- Serper / Google Search (optional API key) for structured web and scholarly discovery.
- Google News RSS as a key-free discovery signal; aggregator pages are not final evidence.
- Wikipedia MediaWiki API for topic/entity discovery and outbound references to primary sources.
- Crossref and OpenAlex for scholarly metadata and abstracts.
- Public web fallback when the optional search key is missing or unavailable.

Search results are candidate discovery, not proof. Prefer and cite original publisher pages.

## 3. Retrieval settings
- Candidate pages: up to 8
- Extract length: up to 8,000 characters per page
- `top_k = 12`
- `min_similarity = 0.015`
- TF-IDF `stop_words = "english"`
- TF-IDF `ngram_range = (1, 2)`
- TF-IDF `sublinear_tf = True`

A similarity score indicates textual relevance, not factual correctness.

## 4. Optional Serper key in Google Colab
1. Open the notebook in Google Colab.
2. Open the Secrets panel (key icon).
3. Add a secret named `SERPER_API_KEY`.
4. Paste your own API key and enable notebook access.
5. Run the configuration and search cells.

Never put the key in notebook source, screenshots, README, or GitHub commits. If no key is set, use the notebook's key-free fallback where available.

## 5. Run one example
After installing dependencies and running setup/model-loading cells, enter this English claim in the Gradio interface:
`Albert Einstein was born in 1879.`

Expected output:
- Verdict: `SUPPORTS`, `REFUTES`, or `NOT ENOUGH INFO`
- Confidence or weighted NLI scores
- Retrieved evidence passages
- Similarity and NLI scores
- Source links when retrieval succeeds

Live results and scores can vary. If retrieval fails or evidence is insufficient, NOT ENOUGH INFO is the safe fallback; it does not mean the claim is false.

## 6. Reproducibility and limitations
- Keep train, validation, and test partitions separate.
- Record the dataset version, sample sizes, random seed, and metrics from the actual run.
- Do not describe historical BERT metrics as end-to-end pipeline metrics.
- Retrieval depends on external providers, network access, and optional API availability.
- NLI predictions can be wrong; inspect source passages before accepting a verdict.
- This is an educational prototype, not the sole basis for high-impact decisions.

## References
- FEVER: https://fever.ai/dataset/fever.html
- DeBERTa NLI: https://huggingface.co/cross-encoder/nli-deberta-v3-base
- BERT base uncased: https://huggingface.co/google-bert/bert-base-uncased
- Serper: https://serper.dev
- MediaWiki API: https://www.mediawiki.org/wiki/API:Main_page
- Crossref API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/
- OpenAlex: https://docs.openalex.org/

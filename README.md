# 🌾 Krishi Khoj · कृषि खोज

**A farmer asks a question in their own language and gets answers that Kisan Call Centre (KCC) experts have already given to other farmers, plus the government schemes that fit their need.**

**Live demo:** https://krishi-khoj.streamlit.app/

Built for the BharatGen Embeddathon 2026 (Techfest, IIT Bombay). **Param 2 Embedding is the only AI model in this product.**

## Problem
India's Kisan Call Centre has answered millions of farmer questions, and the records are public. They are hard to use, though: the questions are logged in short English while the answers are in a dozen Indian languages. A farmer in Uttar Pradesh who types *"गेहूं की पत्तियां पीली पड़ रही हैं"* gets nothing from keyword search over that archive. Government schemes have the same problem: 1,000+ agriculture schemes on myScheme, described in formal English.

## What it does
- **Ask (सवाल पूछें):** type a farming question in Hindi, Hinglish, English, Marathi, Kannada and more. Krishi Khoj returns the 5 most similar questions KCC experts have answered, with the expert's answer, crop, state and year. An optional state filter shows local advice. Weak matches are flagged, and the app points the farmer to the KCC helpline 1800-180-1551.
- **Schemes (योजनाएं):** describe the help you need (*"सोलर पंप पर सब्सिडी"*, *"loan for buying a tractor"*) and get matching central and state schemes with benefits, eligibility and how to apply.

**Who it's for:** farmers who type on a phone, and the people who help them: KVK staff, FPO coordinators, agri-input dealers, and Common Service Centre operators.

## How it works
```
Offline (once):  20,000 KCC questions + 1,075 agri schemes ──Param 2 Embedding──▶ vectors (data/*.npy)
Online (per query): farmer's question ──Param 2 Embedding (query instruction)──▶ vector ──cosine──▶ top 5
```
There is no translation model, no LLM and no re-ranker. Matching across languages comes entirely from Param 2's multilingual embedding space.

## Every model call
All calls go through one function, `src/param_client.py::_call`, which POSTs to `https://api-3cf4b59f.bharatgen.com/v1/embeddings` with `model=param2-embedding` and `dimensions=1024`. Vectors are cached in SQLite, so the same text is never sent twice.

| # | Where | What is embedded | Instruction | Volume |
|---|---|---|---|---|
| 1 | `scripts/build_index.py` | 1,075 scheme texts (name + details + benefits + eligibility, ≤1,500 chars) | none (document) | 34 calls, 370,940 tokens |
| 2 | `scripts/build_index.py` | 20,000 KCC records (`Crop: … Farmer question: …`) | none (document) | 625 calls, 511,699 tokens |
| 3 | `app.py` → `src/search.py::Index.search` | the user's query, 1 call per new query | `Retrieve text based on user query.` | live |
| 4 | `evaluation/run_eval.py` | the 64 test queries, plus 300 held-out KCC questions | query instruction | 12 calls, 7,805 tokens |
| 5 | `scripts/export_query_vectors.py` | demo and test queries, shipped in `data/query_vectors.npz` so the demo still works if the API is offline | query instruction | 1 call |

Nothing else is model-based. BM25 (in `src/search.py`, used only as an evaluation baseline) is a classic word-count formula, and all data cleaning is pandas filtering.

## Results
Full details are in [`evaluation/`](evaluation/). The test set is 64 hand-written farmer queries. Relevance is decided by transparent regex rules (crop plus topic, or scheme name) listed in `evaluation/queries.tsv`, so every judgement can be re-checked. Every top-5 result is in `evaluation/outputs.csv`.

| System | Hit@1 | Hit@5 | P@5 | MRR@10 |
|---|---|---|---|---|
| BM25 keyword search | 0.078 | 0.078 | 0.059 | 0.082 |
| **Param 2 Embedding (Krishi Khoj)** | **0.516** | **0.750** | **0.462** | **0.605** |

| Query language | n | Hit@5 BM25 | Hit@5 Param 2 |
|---|---|---|---|
| Hindi (Devanagari) | 30 | 0.00 | **0.87** |
| English | 10 | 0.40 | **1.00** |
| Hinglish (Roman script) | 10 | 0.10 | **0.60** |
| Other languages* (Marathi, Kannada, Gujarati, Tamil, Telugu, Punjabi, Bengali) | 14 | 0.00 | 0.43 |

\* We drafted these queries ourselves, and no native speaker has checked them.

- **Schemes:** Hit@5 = **1.00** (16/16), Hit@1 = 0.875.
- **Automatic template test** (300 held-out English KCC questions; a hit means another record with the identical expert answer appears in the top 5): Param 2 0.293, BM25 0.313. In English-to-English matching of short logged questions, keyword overlap is already a strong signal. Param 2's advantage is cross-lingual.
- **Known failures:** Bengali and Punjabi queries, Telugu queries about paddy, and Hinglish pest names (*"gulabi sundi"*, *"mahu"*) often match the right crop but the wrong problem. Rare topics with ≤4 records (sugarcane termite, cattle FMD) are also missed.

## Languages tested
Hindi, English and Hinglish were written and checked by our team (native speakers). Marathi, Kannada, Gujarati, Tamil, Telugu, Punjabi and Bengali were drafted and are not checked. The answers in the corpus come from KCC records in 20+ Indian languages.

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env          # put your PARAM_API_KEY in it
streamlit run app.py          # uses the precomputed vectors in data/
```
To rebuild from scratch:
```bash
python scripts/fetch_data.py          # needs huggingface_hub
python scripts/prepare_data.py
python scripts/build_index.py         # ~4.5 min, ~88 credits
python scripts/export_query_vectors.py
python evaluation/run_eval.py         # needs tabulate
```

## Repository layout
```
app.py                  Streamlit app (Ask + Schemes)
src/param_client.py     the only model client (Param 2 Embedding), with cache
src/search.py           cosine search + BM25 baseline
src/corpus.py           how records become embedded text
scripts/                data download, cleaning, embedding
data/                   cleaned corpora + precomputed vectors
evaluation/             queries, outputs, metrics, RESULTS.md
```

## Future plans
Voice input via a keyboard's built-in dictation, so no extra model is needed; the full 1M-record KCC archive; district-level filtering; a WhatsApp interface; a "trending problems this week" view built from clustering new KCC calls; and native-speaker checks for all 22 languages.

## Data and credits
- Kisan Call Centre transcripts, Government of India (data.gov.in), via Hugging Face `Omegaindebt/Kisan_Call_Centre_Transcripts`
- myScheme.gov.in scheme data via Hugging Face `pramanikkunal65/GovtScheme_AI` (we use only the CSV, never its prebuilt index)
- Param 2 Embedding by BharatGen

**Team:** Sambhav Jain, Azlaan Ali Ladha

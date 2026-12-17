# BharatGen Embeddathon 2026: game plan

Build window: **16 Dec, 6 pm → 17 Dec, 6 pm IST**. Submit by **5 pm** to leave a buffer.
Only AI model allowed: **Param 2 Embedding**, through the API. The API also stops at 6 pm on 17 Dec.

---

## 1. The idea: **Krishi Khoj**, an expert-answer finder for farmers (working name)

> A farmer types a question in their own language, such as Hindi, Marathi, Tamil or Punjabi. Krishi Khoj shows
> the answers that government agriculture experts already gave to farmers with the same problem. It also shows
> the government schemes that fit the farmer, even when those answers and schemes are written in another language.

### Why this idea, and not the schemes finder on its own
| Judging criterion | How Krishi Khoj scores |
|---|---|
| Useful | Farmers are about 45% of India's workforce. The Kisan Call Centre (KCC) helpline receives millions of calls, and many questions repeat (the same pest, the same dose). We show answers that already exist, instantly. |
| Serves India | Cross-language matching sits at the heart of the product, and the data really is mixed: KCC questions are logged in English, while the answers are in Punjabi, Hindi, Kannada, Gujarati and other languages. |
| Works end to end | It's simple retrieval with no generated text, so there's little that can break. |
| Quality of results | **We get labelled test data for free** (see section 5), so we can report real numbers. Most teams won't have any. |
| Clearly explained | One sentence covers it: "Ask in your language, get the expert answer." |

The schemes finder is the obvious pick, and many teams will build it. We still include it, as the second tab, because
106k of the 1M KCC calls are questions about government schemes. Using both datasets lets us show three uses of
embeddings: **search, matching and grouping**.

### Features, in priority order
1. **MVP: Ask.** Query in any of the 22 languages → top 5 expert answers. Each shows crop, state, season, date and
   the matching passage. Filters for state, crop and season use plain metadata, not AI.
2. **Schemes.** The same query is also matched against about 600 agriculture schemes from the myScheme dataset of 4,644 schemes.
   Each result shows the best-matching sentence from the scheme's eligibility or benefits text, which explains why it matched.
3. **Stretch: Trends.** For a chosen district or crop, cluster recent questions with k-means on the embeddings and show the top
   problem themes, each with sample questions. This is aimed at KVK and agriculture officers.
4. **Stretch: duplicate collapse.** Answers that say the same thing are merged into one card showing "advised N times".

---

## 2. Data, checked on 14 Dec

| Source | What it is | Size | Credit |
|---|---|---|---|
| [Omegaindebt/Kisan_Call_Centre_Transcripts](https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts) (Hugging Face mirror of data.gov.in KCC) | QueryText, KccAns, State, District, Crop, QueryType, Season, date | 1,000,000 rows, 122 MB parquet, 2009–2024 | KCC / Ministry of Agriculture, data.gov.in (Government Open Data License) |
| [pramanikkunal65/GovtScheme_AI](https://huggingface.co/datasets/pramanikkunal65/GovtScheme_AI) (scraped from myScheme) | name, state, details, eligibility, benefits, application process | 4,644 schemes, about 10 MB; about 630 mention agriculture | myscheme.gov.in (MeitY) |

Findings about the KCC data:
- QueryType: Weather 342k (**drop it**, it goes stale), Plant Protection 200k, Govt Schemes 106k, Nutrient 37k,
  Fertilizer 35k, Cultural Practices 34k, Market 31k, Varieties 19k, Weed 15k.
- Answers are short: median 72 characters. Questions are mostly English: median 33 characters.
- Many answers are junk, such as "call again", toll-free numbers or bank status. They need cleaning rules.
- The top states are UP, Rajasthan, Maharashtra, MP, Haryana, Punjab, Gujarat, Bihar, TN and Karnataka. That gives good spread across languages.

**Corpus target**: after filtering and removing duplicates, **20k–50k high-quality question and answer pairs**. The final number depends on the API rate limits we see at 6 pm.

---

## 3. Rules and how we stay compliant

- Exactly **one** file calls a model: `embed.py`. Every call is logged. The README lists every call site.
- **Not allowed** in the product: LLMs, translation, OCR, speech-to-text (including the browser's Web Speech API),
  other embedders, re-rankers, and ML language detectors such as `langdetect` or `fasttext-lid`.
- **Allowed**, because these aren't AI models: BM25 or keyword search, FAISS or NumPy cosine similarity, k-means,
  metadata filters, and detecting the script from Unicode ranges.
  (**Confirm at the briefing** that BM25 and k-means are fine.)
- Interface text in each language is written by us at build time. Static translations are allowed because the rule covers only what runs inside the product.
- Before 6 pm on 16 Dec: **plan and design only**. No product code. Data exploration was done in a scratch folder only.

---

## 4. Architecture

```
offline (during the window, ASAP):
  KCC parquet ─► clean/filter/dedupe ─► docs.parquet ─► embed.py (batched, cached, retry) ─► kcc_vecs.npy
  schemes json ─► split into fields/sentences ─► embed.py ─► scheme_vecs.npy (+ sentence vecs for "why")

online:
  query ─► embed.py (with disk cache) ─► cosine vs kcc_vecs  (+ optional BM25 hybrid) ─► filters ─► top-5 answers
                                    └──► cosine vs scheme_vecs ─► top-3 schemes + best sentence
```
- Stack: Python, pandas, NumPy or FAISS, and **Streamlit** (quickest working UI; switch to FastAPI plus HTML if time allows), with Noto Indic fonts.
- **Embedding cache**: a key-value store (SQLite) mapping (text hash → vector). Rerunning anything never calls the API twice for the same text.
- **API-shutdown fallback**: before 6 pm on 17 Dec, embed about 50 demo queries in 6 or more languages and cache them. After the API stops, the deployed app
  still answers those queries and shows a notice for new ones. Record a 2-minute screen video as well.
- What to embed: test (a) the question only, (b) the answer only, (c) question + answer together, and score each as the max cosine. Keep the best on our test set.
- Deploy: Hugging Face Spaces (Streamlit) or Streamlit Community Cloud. Keep the API key in secrets and never commit it.

---

## 5. Testing and evaluation (the "short evaluation" deliverable)

1. **Automatic test set from KCC.** KCC agents paste template answers, so many different questions share an identical answer.
   Take 1,000 questions whose normalised answer appears at least twice and remove them from the index. A hit means any retrieved record
   has the same answer. Report Recall@1/5, MRR@10 and nDCG@10.
2. **Cross-language test set, hand-made** (`eval_queries_draft.md`): about 30 Hindi questions in Devanagari, 10 in Hinglish, 10 in English (all native, written by us),
   and 14 in other languages (drafted, flagged as unchecked). During the window, each is labelled with its matching KCC answer group or scheme.
   Report a table of query language × answer language.
3. **Baselines**: BM25 on the English questions only, against Param 2 Embedding, against hybrid. The main result to show: BM25 scores close to **0** on
   non-English queries, while the embedding search still finds the answers.
4. **Schemes check**: about 30 farmer-profile queries, each with schemes we've labelled by hand. Report Precision@3.
5. **Failure analysis**: 5 examples of bad results, with the reason for each. Judges value honesty.
6. **Tuning**: what to embed, the hybrid weight α, the similarity cut-off for "no good answer found", and the number of k-means clusters.

---

## 6. Hour-by-hour plan for the 24 hours

| IST | Work | Done when |
|---|---|---|
| **16 Dec 10:00** | Attend the launch and the **briefing** (compulsory). Write down the full scoring rubric and ask the questions in section 7 | All questions answered |
| 16 Dec ≤17:00 | Registration confirmed and Team ID saved | |
| **18:00–19:00** | API smoke test: vector size, batch size, rate limit, latency, maximum input length, whether a query or passage prefix is needed. Run 10 quick Hindi↔English↔Tamil sanity pairs | We know the throughput |
| 19:00–21:00 | `embed.py` (batching, retry, cache, call log) and the KCC clean/filter/dedupe step. Start embedding the corpus in the background | Corpus embedding running |
| 21:00–00:00 | Retrieval code and a basic Streamlit app: query → top 5. **The MVP works end to end** | Demo-able |
| 00:00–03:00 | Schemes index and tab, the "why it matched" sentence, filters | Both tabs live |
| 03:00–07:00 | Take turns sleeping. Build the test sets, run the automatic test set, run the BM25 baseline | First metrics |
| 07:00–11:00 | Tuning (embedding choice, hybrid, cut-off), then the Trends tab if we're on schedule | Best setting chosen |
| 11:00–14:00 | Polish the interface (interface text in each language, mobile layout), deploy, **cache the 50 demo queries** | Public URL works |
| 14:00–16:00 | Write the README (what it does, every model call, data credits), EVALUATION.md, record the demo video | Docs complete |
| 16:00–17:00 | Do a fresh-clone test and **submit** (the team leader submits once) | Submitted |
| 17:00–18:00 | Buffer. Last re-embed of any extra demo queries before the API stops | |

Cut list if behind schedule: Trends → duplicate collapse → hybrid BM25 → schemes tab. The MVP (Ask) and the evaluation are never cut.

---

## 7. Questions for the briefing or the Doubt section
1. API limits: requests per minute, tokens per day, batch size, maximum input length, vector size. Does it need a query or passage instruction prefix?
2. Do judges test the live demo after the API stops at 6 pm on 17 Dec? Are cached embeddings acceptable?
3. Are BM25, k-means and other classic non-neural methods allowed inside the product?
4. Can we download and explore public datasets before 6 pm on 16 Dec?
5. Is there a format for the README's list of model calls, or for the evaluation?

## 8. Team (2 people, English + Hindi)
- **A: data and search.** KCC cleaning, `embed.py`, corpus embedding, retrieval, test-set scripts, tuning.
- **B: product and story.** Streamlit interface (Hindi and English labels), schemes tab, deployment, demo-query cache, README, EVALUATION.md, video.
- Both: write and label the test questions (Hindi and English are native for us). Sleep in turns: A 03:00–06:00, B 06:00–09:00.
- **Language strategy**: Hindi is the lead language, because the Hindi-speaking states (UP, Rajasthan, MP, Haryana, Bihar) make up about 51% of KCC calls.
  We also test Hinglish written in English letters ("gehu me peela pan"), since that's how many farmers type.
  Other languages: we use a small set of drafted questions, clearly labelled in the evaluation as "not checked by a native speaker" unless someone on campus checks them.

## 9. Before 16 Dec
- [ ] Register on techfest.org (closes 16 Dec, 5 pm). Save the Team ID
- [x] Roles decided (section 8)
- [ ] Review and extend the drafted test questions in `eval_queries_draft.md` (allowed as planning)
- [ ] Sketch the 2–3 screens: Ask, Schemes, Trends
- [ ] Create accounts: GitHub, Hugging Face (Spaces) or Streamlit Cloud
- [ ] Charge laptops, check the internet backup, install Python 3.11 on both machines

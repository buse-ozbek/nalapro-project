# NALAPRO Project — Text Classification on 20 Newsgroups

This repository contains four experiments in text classification on the
20 Newsgroups dataset (`sklearn.datasets.fetch_20newsgroups`), plus a
bonus parameter-efficient fine-tuning experiment, each applying a
different family of NLP techniques to the same train/test split
(11,314 / 7,532 documents, 20 classes). The four core tasks form a
progression from classical vectorisation to a 70-billion-parameter LLM,
all evaluated with the same metrics (accuracy + macro F1) for a direct
comparison. The bonus task uses QLoRA to fine-tune a smaller Llama
model and quantify how much fine-tuning improves an LLM on this task.
The full scientific write-up will be at the report. Notebooks contain
the code and outputs; the report contains the discussion and analysis.

## Results summary

| Task | Approach | Accuracy | Macro F1 |
|---|---|---:|---:|
| 1b | Word2Vec mean + 2-layer MLP | 0.7266 | 0.7146 |
| 1c | TF-IDF + 2-layer MLP | 0.8178 | 0.8122 |
| 1d | TF-IDF-weighted Word2Vec + 2-layer MLP | 0.7230 | 0.7141 |
| 2 | BERT base (full fine-tune) | 0.8278 | 0.8177 |
| 2 (exp.) | BERT base (frozen body, head only) | 0.0738 | 0.0425 |
| 3 | BERT base (MLM-adapted + fine-tune) | **0.8401** | **0.8321** |
| 4 zero-shot | Llama-3.3 70B Instruct (Vertex AI MaaS) | 0.7185 | 0.6850 |
| 4 few-shot | Llama-3.3 70B Instruct, 4 examples | 0.7379 | 0.6989 |
| Bonus (baseline) | Llama-3.2 1B Instruct, zero-shot | 0.1150 | 0.0770 |
| Bonus (baseline) | Llama-3.2 1B Instruct, few-shot | 0.0750 | 0.0428 |
| Bonus | Llama-3.2 1B Instruct, QLoRA fine-tune | **0.7250** | **0.7048** |

> Bonus is evaluated on the same fixed 200-document subset of the test
> set used in Task 4 (seed=42), so the three rows above are directly
> comparable to each other and to the Task 4 numbers on the same 200
> documents (Task 4 was additionally evaluated on the full 7,532-doc
> test set; the 0.7185 / 0.7379 figures above are the full-set numbers).

## Notebooks

- **`Task1.ipynb`** — Preprocessing, Word2Vec (1-epoch vs 20-epoch
  comparison), TF-IDF, and a TF-IDF-weighted Word2Vec experiment, all
  fed into a 2-layer MLP with ReLU. Covers sub-tasks 1.a, 1.b, 1.c, 1.d.
- **`Task2.ipynb`** — Fine-tuning `bert-base-cased` with HuggingFace
  Trainer, plus a frozen-body ablation experiment.
- **`Task3.ipynb`** — Two-phase training: continued MLM pretraining on
  the newsgroup texts, followed by classification fine-tuning of the
  domain-adapted model.
- **`Task4.ipynb`** — Llama-3.3-70B zero-shot and few-shot classification
  via the Vertex AI OpenAI-compatible Chat Completions API. Includes
  the recovery logic for handling 1-hour token expiry on long runs.
- **`Bonus.ipynb`** — Parameter-efficient fine-tuning of
  Llama-3.2-1B-Instruct using QLoRA (4-bit NF4 base + LoRA adapters on
  `q_proj`/`v_proj` + fp32 classification head). The same 1B model is
  also evaluated in prompt-only zero-shot and few-shot settings on the
  same 200-document test set, so the three configurations isolate the
  effect of fine-tuning on a fixed base model.

## How to reproduce

The dataset is fetched automatically by `sklearn.datasets.fetch_20newsgroups`
(it is **not** stored in this repository, per the project instructions).

- Tasks 1, 2, 3: open the notebook in Colab, select a GPU runtime, run
  all cells. Tasks 2 and 3 require a GPU; Task 1 runs on CPU.
- Task 4: requires (a) a Google Cloud project with Vertex AI enabled
  and the Meta/Llama Community License accepted on the Llama 3.3 model
  card in Vertex AI Model Garden, (b) `auth.authenticate_user()` from
  `google.colab` (standard Colab, not Colab Enterprise), and (c) GCP
  billing (free education voucher used here). Replace `PROJECT_ID` in
  Cell 2 with your own GCP project ID.
- Bonus: requires (a) a HuggingFace account with access to
  `meta-llama/Llama-3.2-1B-Instruct` (gated model — accept the licence
  on the model card) and a Read token, and (b) a T4 GPU runtime
  (Colab Pro recommended for stability over the ~1 hour run). Paste
  the HF token into the login cell and run all.

## Experiment tracking

Weights & Biases dashboard: <https://wandb.ai/buse-ozbek-hochschule-luzern/nalapro-project>

## Tools used

- **NumPy, scikit-learn, NLTK, gensim** — preprocessing, vectorisation,
  metrics
- **PyTorch** — Task 1 neural network
- **HuggingFace Transformers, Datasets, Evaluate, Accelerate** — Tasks
  2 and 3 (BERT fine-tuning + MLM adaptation)
- **OpenAI Python library + google-auth** — Task 4 (calling Llama-3.3
  on Vertex AI via the OpenAI-compatible Chat Completions API)
- **Google Cloud Vertex AI (Model-as-a-Service)** — hosting and serving
  Llama-3.3 70B
- **HuggingFace PEFT, bitsandbytes** — Bonus task (LoRA adapters,
  4-bit NF4 quantisation for QLoRA)
- **AI assistant: Claude (Anthropic)** — used for coding and debugging
  assistance. All code was reviewed and is understood by the author.

## Author

Buse Özbek, HSLU Natural Language Processing Course, 2026.
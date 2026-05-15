# CS Course RAG Chatbot

An exam-preparation chatbot for CS 639 (Data Management for Data Science) at UW-Madison, built with three complementary LLM techniques: baseline prompting, LoRA fine-tuning, and Retrieval-Augmented Generation (RAG).

---

## Overview

| Approach | Method | Outcome |
|---|---|---|
| Baseline | Pre-trained Llama-3.2-1B-Instruct (4-bit) | Hallucinated or generic answers on course-specific questions |
| Fine-tuned | LoRA on Qwen-generated QA pairs | Improved domain fluency; lower perplexity on held-out set |
| RAG | Elasticsearch BM25 + Haystack orchestration | Grounded, accurate answers sourced from lecture transcripts |

---

## Architecture

### Section 2 — Fine-Tuning Pipeline

```
23 lecture transcripts (.txt)
        │
        ▼
   clean_transcript()          — strip noise markers, normalise whitespace
        │
        ▼
   fixed_size_chunks()         — 512-token overlapping windows (overlap=50)
        │
        ▼
   Qwen2.5-7B-Instruct         — teacher model: generates 3 exam-style QA pairs per chunk
        │
        ▼
   ~N QA pairs (qa_pairs.json) — formatted as chat-template training examples
        │
        ▼
   SFTTrainer + LoRA (r=8)     — fine-tunes Llama-3.2-1B-Instruct (4-bit NF4, bfloat16)
        │
        ▼
   Perplexity evaluation        — base model vs. fine-tuned on 10 % held-out test set
```

### Section 3 — RAG Pipeline

```
User query
    │
    ▼
ElasticsearchBM25Retriever  — top-k=3 chunks from sentence-level index
    │
    ▼
ChatPromptBuilder           — injects retrieved context into prompt template
    │
    ▼
Llama-3.2-1B-Instruct       — HuggingFace Inference API (serverless)
    │
    ▼
Streamlit UI                — chat interface with expandable retrieved-docs sidebar
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| LLMs | Meta Llama-3.2-1B-Instruct · Qwen2.5-7B-Instruct |
| Quantization | BitsAndBytes 4-bit NF4 (bfloat16 compute) |
| Fine-tuning | HuggingFace PEFT (LoRA) · TRL (SFTTrainer) |
| Retrieval | Elasticsearch (Elastic Cloud) · Haystack `elasticsearch-haystack` |
| Orchestration | Haystack AI pipelines |
| Interface | Streamlit |
| Data | 23 CS 639 lecture transcripts |

---

## Key Results

- **Fine-tuning**: LoRA reduced perplexity on the held-out QA test set, confirming domain adaptation. The fine-tuned model answered course-specific questions (e.g., NoSQL databases covered in lectures, SQL window function semantics) with correct terminology where the base model produced generic responses.

- **Chunking strategy**: Sentence-level chunking achieved higher Precision@3 than fixed-size (512-token) chunking in a manual BM25 retrieval evaluation over 5 exam-style questions. Sentence boundaries prevent keywords from being split across chunks, which improves BM25 term-matching precision.

- **RAG vs. fine-tuning**: RAG produced more factually grounded answers for specific lecture content, since it retrieves directly from source documents at inference time. The fine-tuned model showed better domain fluency but occasionally hallucinated course-specific details on questions not well-represented in the training set.

---

## Project Structure

```
.
├── notebook.ipynb      # End-to-end pipeline: baseline → fine-tuning → RAG
├── app.py              # Standalone Streamlit chatbot (Section 3 UI)
├── requirements.txt
├── .gitignore
└── README.md
```

> `transcripts/` and `qa_pairs.json` are excluded from version control (see `.gitignore`).
> To reproduce, place the 23 lecture `.txt` files in `transcripts/transcripts/` before running Section 0.

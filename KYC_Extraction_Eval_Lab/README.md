# KYC Extraction Eval Lab

A small language model reads onboarding documents and returns five fields. The point of the project is what surrounds the model: finding out how it fails, catching wrong answers without knowing the right ones, and refusing an update that breaks something old.

**Stack:** Python, PyTorch, FastAPI, SQL (SQLite), HTML and JavaScript

All documents and people are generated. The model is a 0.6 million parameter character-level GPT trained here from scratch. **It is not a commercial LLM**, and results on real documents would be much worse.

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest
python -m lab.evaluate                 # uses the trained weights in models/, about 1 minute
uvicorn lab.main:app                   # http://127.0.0.1:8000
python -m lab.train                    # optional, about 40 minutes on two CPU cores
```

## The story in three evals

Every row uses 1,000 new documents. "Right" means all five fields.

| Version | Known layouts | New layouts | File |
|---|---|---|---|
| 1. Learned position embeddings, fixed layouts | 29.2% | 0% | `first_model_evals.json` |
| 2. Rotary embeddings, random labels and order | 100% | 0% | `evals.json` (base) |
| 3. Version 2 + LoRA on 400 new documents | **34.6%** | 97.2% | `adapter_without_replay_evals.json` |
| 4. Version 2 + LoRA, half of each batch from known layouts | 100% | **98.5%** | `evals.json` (adapted) |

- **1 to 2.** Failure causes showed values miscopied or invented. Copying depends on distance, not absolute position, so rotary embeddings suit it better. The training data changed at the same time, so the gain is not from one cause alone.
- **3.** The release gate refused this adapter: known layouts fell from 100% to 34.6%. An average over both sets hides that.
- **4.** Mixing in known documents fixed the forgetting.

The test documents were regenerated with new seeds for versions 2-3 and again for version 4.

## Checks that need no answer key

- Each value must appear in the document, after normalizing dates and countries.
- The least certain character of a field must pass a confidence floor, chosen on separate tuning data.
- In version 4, 15 of 1,000 new-layout documents were wrong. All 15 went to review, along with no correct ones. None of the 1,985 accepted documents was wrong.

## LoRA

`lab/model.py` writes it out: a frozen layer plus a rank-8 correction that starts at zero. It trains 49,152 values, 8% of the model size, and takes under 4 minutes on two cores.

## Limits

- Documents are at most 200 characters of clean ASCII text. No images or OCR.
- The new layouts are two templates. A third unseen template would likely fail, as version 2 did here.
- A value copied correctly from the wrong place passes the first check. Only the confidence floor can catch it.
- No login on the review page.

# NikhutRAG

An Efficient and Lightweight Hallucination Detection Framework for RAG Using SLMs.
Final-year design project, CSE, United International University.

Give it a **context**, a **question** and an **LLM's answer**. It returns one verdict, in
Bangla or English, using small models that run on an ordinary PC with no API calls.

| Verdict | Meaning |
|---|---|
| Not hallucinated | The context supports the answer, and it answers the question |
| Hallucinated | The context does not support it (the words are marked), or it does not answer the question |
| No answer given | The LLM declined to answer, so there is no claim to check |

## How it works

Each language has two small encoders, and either one can flag the answer.

1. **Context check** (the main model). Reads context, question and answer together and
   classifies every answer word as supported or not. Bangla: BanglaBERT (110M parameters).
   English: ModernBERT-base (150M).
2. **Question check.** Reads only the question and the answer, and decides whether the answer
   addresses the question. The context check misses this case almost entirely.

## Results

**Context check, Bangla** (588 test answers, no passage shared with training):

| System | Example F1 | Word F1 | Span F1 |
|---|---|---|---|
| Word-overlap baseline | 0.686 | 0.370 | 0.089 |
| Gemma 4 12B as judge | 0.849 | 0.755 | 0.479 |
| BanglaBERT, 3 seeds | 0.924 ± 0.004 | 0.835 ± 0.007 | 0.583 ± 0.016 |
| BanglaBERT + 1,000 reworded answers, 3 seeds | 0.930 ± 0.009 | 0.841 ± 0.011 | 0.582 ± 0.032 |

**Context check, English** (official RAGTruth test set, 2,700 answers, one seed): example F1
**76.6%**. Published: Luna 65.4%, LettuceDetect-base 76.1%, LettuceDetect-large 79.2%.
Word-overlap baseline: 51.9%.

**Question check** (accuracy on automatically built question-answer pairs, one seed):

| Language | Word-overlap baseline | Model |
|---|---|---|
| Bangla | 69.1% | 89.4% |
| English | 76.7% | 92.9% |

**Speed** (both checks, CPU, median of 30 test examples): Bangla 127 ms, English 509 ms.

## Known limits

- English misses the project's 200 ms target.
- The English model raises false alarms on contexts of only one or two sentences, and on
  answers of only a few words.
- English marks whole phrases, as RAGTruth's annotators did. The demo shows the words missing
  from the context in red and the rest of the phrase with a dotted underline.
- The Bangla model is weakest on swapped names and on answers that leave something out.
- The question-check pairs were made by swapping questions, not labelled by people. The
  check can still confuse "when" with "where" for the same event.

## Run the demo

**1. Get the trained models.** They are too large for GitHub. Download
`SHARE_nikhutrag_models.zip` (2.1 GB) from
[Google Drive](https://drive.google.com/drive/folders/1Do-TlhXCIsI8v70etWffdtfdAdNknbX3?usp=sharing)
and extract it into the project folder, so that these four folders exist:

- `outputs/checkpoints/banglabert-full-bangla_plus_reworded-e10-s43`
- `outputs/checkpoints/ModernBERT-base-full-ragtruth`
- `outputs/relevance/banglabert-qcheck-s42`
- `outputs/relevance/ModernBERT-base-qcheck-squad-s42`

**2. Install and start** (Windows PowerShell, from the project folder):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

After the first setup, just double-click `start_demo.bat`. It opens the demo in the browser; close
its window to stop it.

The API gives the same verdict and detects the language:
`.venv\Scripts\python.exe -m uvicorn app.api:app`, then POST `question`, `context` and
`answer` to `/detect`.

## Code

| Path | Contents |
|---|---|
| `src/train.py`, `src/data.py`, `src/model.py` | Context check: data, training, inference |
| `src/relevance.py` | Question check: data, training, inference |
| `src/evaluate.py`, `src/baselines.py` | Metrics and the word-overlap baseline |
| `src/llm_judge.py` | LLM-as-a-judge comparison |
| `app/` | Streamlit demo and FastAPI backend |
| `outputs/metrics/` | Scores of every run |
| `data/` | The Bangla dataset and the reworded answers |

## Training data not included

Only training needs these; the demo does not.

- **RAGTruth:** see the instructions at the top of `src/data_ragtruth.py`.
- **SQuAD v1.1** (English question check):

```powershell
mkdir data/squad
curl.exe -L -o data/squad/train-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json
curl.exe -L -o data/squad/dev-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
```

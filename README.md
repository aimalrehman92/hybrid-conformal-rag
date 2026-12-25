# An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering

**Muhammad Aimal Rehman and Chi-Kuang Yeh**

Does combining lexical and dense retrieval help a RAG system answer more questions once a conformal filter can withhold answers? We compare BM25, dense retrieval, and hybrid retrieval by reciprocal rank fusion on SQuAD, NewsQA, and HotpotQA.

At the 90% factuality target, hybrid retrieval returned more answers than dense retrieval at both depths. BM25 returned the most answers and had the highest exact match among returned answers at both depths.

## Main results

Original test split after filtering, with equal weight for each dataset. All values are percentages.

| Passages | Retriever | Marginal factuality | Exact match among returned answers | Answer rate |
| ---: | --- | ---: | ---: | ---: |
| 3 | BM25 | 93.44 | 58.63 | 64.89 |
| 3 | Dense | 93.00 | 54.01 | 52.11 |
| 3 | Hybrid | 93.78 | 56.07 | 60.44 |
| 5 | BM25 | 93.56 | 56.56 | 67.00 |
| 5 | Dense | 92.89 | 53.97 | 57.22 |
| 5 | Hybrid | 94.67 | 54.58 | 62.56 |

Marginal factuality is one minus the fraction of all questions that receive an answer judged unsupported. An abstention therefore counts toward marginal factuality. Answer rate measures how often the system returns a nonempty answer. Exact match measures how often those returned answers match a normalized reference.

## Reproduce the tables and figures

**Required input:** an authorized copy of `Hybrid_RAG_01_Results.zip`. This repository excludes benchmark text, raw responses, and request logs. A fresh clone alone cannot reproduce the results. Keep the archive intact and place it in `notebooks/upload/`.

From the repository root on macOS or Linux, use Python 3.12 and run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_analysis.py
```

The runner executes the code cells of [Notebook 02](notebooks/Hybrid_RAG_02.ipynb) in order. It requires no API key and makes no paid requests. Each run replaces the analysis ZIP at `notebooks/Hybrid_RAG_02_v1/Hybrid_RAG_02_Results.zip`. A successful run prints `PASS • 8,262 result rows • 51 partitions • 0 API calls`.

| File inside the output archive | Contents |
| --- | --- |
| `primary/02_macro_results.csv` | Dataset averages used in the table above. Filter to method CP and target 90. |
| `primary/01_dataset_results.csv` | Results for each dataset |
| `primary/03_paired_comparisons.csv` | Paired comparisons on the original partition |
| `sensitivity/` | Results across the original and 50 additional partitions |
| `figures/` | Target sweeps and paired effects in PNG and SVG formats |

To use Google Colab instead, run Notebook 02 with the Drive account used for generation or upload the completed input archive when prompted.

## Regenerate answers and judgments

[Notebook 01](notebooks/Hybrid_RAG_01_v2.ipynb) runs in Google Colab on a CPU runtime. It starts from frozen retrieval inputs for 1,500 questions, yielding 9,000 evaluation rows across three retrieval strategies and two depths.

1. Obtain the study's authorized `retrieval.json.gz` file. It is also included in the completed Notebook 01 results archive. The notebook checks the file's SHA-256 digest. Raw benchmark downloads alone do not supply the frozen rankings.
2. Upload the file when prompted or place it in `MyDrive/Hybrid_RAG_01_v1/`. Leave `RUN_PAID` off for the setup check. The notebook installs its Colab-specific dependencies.
3. To generate new answers and judgments, configure `OPENAI_API_KEY` in Colab Secrets, review the spending limit, and enable `RUN_PAID`. This step incurs API charges. Reuse the same Drive folder to resume.
4. After the final validation passes, use `MyDrive/Hybrid_RAG_01_v1/Hybrid_RAG_01_Results.zip` as input to Notebook 02. Fresh model responses may differ from the archived run.

## Citation

Muhammad Aimal Rehman and Chi-Kuang Yeh. *An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering*. Manuscript.

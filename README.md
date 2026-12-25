# Hybrid retrieval under conformal filtering

Code for *How Much of the Hybrid Retrieval Advantage Survives? Answer Availability under Conformal Filtering*.

The study compares sparse, dense and hybrid retrieval on SQuAD, NewsQA and HotpotQA. It measures factuality, correctness and answer availability at two retrieval depths.

## Reproduce the analysis without API calls

Open `notebooks/Hybrid_RAG_02.ipynb` in Jupyter with NumPy, pandas, Matplotlib and IPython installed. Place the authorized `Hybrid_RAG_01_Results.zip` in `notebooks/upload/` and run all cells from the notebook directory. The notebook writes tables and figures under `Hybrid_RAG_02_v1/`. Expect 8,262 result rows across 51 partitions.

In Colab, use the same Drive account as Notebook 01 or select the results ZIP when prompted.

## Regenerate answers and judgments

Open `notebooks/Hybrid_RAG_01_v2.ipynb` in Colab. Use a CPU runtime and supply the frozen `retrieval.json.gz` when prompted or place it in `MyDrive/Hybrid_RAG_01_v1/`. The notebook checks its SHA-256 digest. Leave RUN_PAID off for setup. Paid generation and evaluation require OPENAI_API_KEY in Colab Secrets. Review the budget before enabling paid requests. Reuse the same Drive folder to resume.

## Data access

The Git repository contains code only. Both workflows require authorized study inputs. The frozen file is also the retrieval.json.gz member of the completed Notebook 01 ZIP. Keep benchmark text, request logs, credentials and Drive checkpoints private.

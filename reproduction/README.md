# Offline reproduction of the filtering analysis

From the repository root with Python 3.12, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduction/replay.py
```

After installation, this analysis runs offline without Google Drive, API keys, or the original study ZIP. Each successful run writes or replaces only `reproduction/replay.zip`. Open `primary/02_macro_results.csv` and select CP at target 90 for the main table.

The script uses the analysis code from Notebook 02. It starts with 9,000 frozen scored outcomes. It repeats the group splits, calibration, filtering, matched abstention analysis, comparisons and figure generation. It cannot independently verify retrieval, generation, or the original judgments. For those stages see the notebooks in the parent repository.

The script checks the input digest and compares all 13 output CSVs with archived SHA-256 digests. Two reference files (the decisions and partitions) were recoded before hashing to match the replacement identifiers. Figure bytes may vary by rendering environment.

## Input fields

D01, D02 and D03 identify SQuAD, NewsQA and HotpotQA respectively. The numeric qid follows original question order within each dataset. The group code preserves source membership. The split indicates the original calibration or test set. S, D and H denote BM25, dense and hybrid retrieval. k is passage count. live indicates a returned answer, support records the judge label (blank on abstention), em indicates normalized exact match, and score is the frozen filtering score (−1 on abstention).

Keep these derived outcomes private pending release review.

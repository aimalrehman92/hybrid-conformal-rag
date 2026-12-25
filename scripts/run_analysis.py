"""Execute Notebook 02 locally without changing the source notebook."""
import json
import os
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parents[1] / "notebooks"
    os.chdir(folder)
    name = "Hybrid_RAG_01_Results.zip"
    if not any(p.is_file() for p in (Path(name), Path("upload") / name)):
        raise SystemExit(f"Place {name} in {folder / 'upload'} before running.")
    os.environ["MPLBACKEND"] = "Agg"
    source = Path("Hybrid_RAG_02.ipynb")
    notebook = json.loads(source.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] == "code":
            code = compile("".join(cell["source"]), f"{source} cell {index}", "exec")
            exec(code, namespace)


if __name__ == "__main__":
    main()

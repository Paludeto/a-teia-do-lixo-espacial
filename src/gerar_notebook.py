"""Monta ``relatorio.ipynb`` a partir de ``src/relatorio_celulas.py`` (texto + código).

Uso:  python src/gerar_notebook.py   (depois: jupyter nbconvert --execute relatorio.ipynb)
O arquivo de células usa marcadores ``# %% [markdown]`` e ``# %%`` (formato "percent").
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]


def main() -> None:
    texto = (RAIZ / "src" / "relatorio_celulas.py").read_text(encoding="utf-8")
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for bloco in texto.split("\n# %%")[1:]:
        cab, _, corpo = bloco.partition("\n")
        corpo = corpo.strip("\n")
        if "[markdown]" in cab:
            linhas = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in corpo.split("\n")]
            nb.cells.append(nbf.v4.new_markdown_cell("\n".join(linhas)))
        elif corpo:
            nb.cells.append(nbf.v4.new_code_cell(corpo))
    nbf.write(nb, RAIZ / "relatorio.ipynb")
    print("relatorio.ipynb gerado com", len(nb.cells), "células")


if __name__ == "__main__":
    main()

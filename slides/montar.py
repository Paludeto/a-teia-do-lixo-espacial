"""Monta ``slides/apresentacao.html`` a partir das fontes do deck em ``slides/project``.

Uso:  python slides/montar.py

As fontes (``project/deck.json``, ``project/deck.css`` e um HTML por slide em
``project/slides``) são exatamente os arquivos do deck publicado como artifact do Claude.
Lá as figuras são referenciadas por ``/_blob/<id>``; aqui cada id é trocado pelo PNG
correspondente em ``figures/``, para que a apresentação abra em qualquer navegador.
"""
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PROJ = AQUI / "project"

# id do asset no artifact -> figura do repositório
FIGURAS = {
    "9020f3fa1f3ac87c3329e2bc317def21": "01_populacao.png",
    "dbbcbd62f23c0b27756787182c9f468b": "04_centralidades.png",
    "b45380c5948220f5469a791ec1f18598": "05_comunidades.png",
    "6c406cceb31bf761da9fa0c6f91054ee": "06_robustez.png",
    "f3ccb326751826445324de5da2b7e6a9": "07_fragmentacao.png",
    "f13078754de4cfa7c2c5182f04e22bd2": "08_cascata.png",
    "6e35d333eb7257b8ab414c2d94259478": "09_assortatividade.png",
}

BASE_CSS = """
html { background: #05070f; }
body { margin: 0; counter-reset: pagina; }
h1, h2, h3, p { margin: 0; }
h1 { font-size: 96px; } h2 { font-size: 64px; } h3 { font-size: 44px; } p { font-size: 32px; }
.palco { margin: 24px auto; overflow: hidden; }
section { position: relative; width: 1920px; height: 1080px; overflow: hidden; transform-origin: top left; }
section > aside { display: none; }
@page { size: 1920px 1080px; margin: 0; }
@media print {
  html { background: none; }
  .palco { margin: 0; width: 1920px !important; height: 1080px !important; page-break-after: always; }
  section { transform: none !important; animation: none; }
  section * { animation: none !important; }
}
"""

ESCALA_JS = """
function ajustar() {
  const e = Math.min((window.innerWidth - 48) / 1920, (window.innerHeight - 48) / 1080);
  document.querySelectorAll('.palco').forEach(p => {
    p.style.width = 1920 * e + 'px'; p.style.height = 1080 * e + 'px';
    p.firstElementChild.style.transform = 'scale(' + e + ')';
  });
}
window.addEventListener('resize', ajustar); ajustar();
document.addEventListener('keydown', ev => {
  const d = {ArrowRight: 1, ArrowDown: 1, PageDown: 1, ' ': 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1}[ev.key];
  if (!d) return;
  ev.preventDefault();
  const ps = [...document.querySelectorAll('.palco')];
  const atual = ps.findIndex(p => p.getBoundingClientRect().bottom > 40);
  const alvo = ps[Math.max(0, Math.min(ps.length - 1, atual + d))];
  window.scrollTo({top: alvo.offsetTop - 24});
});
"""


def main() -> None:
    deck = json.loads((PROJ / "deck.json").read_text(encoding="utf-8"))
    css = (PROJ / "deck.css").read_text(encoding="utf-8")
    fontes = "\n".join(f'<link rel="stylesheet" href="{f["href"]}">'
                       for f in deck["faces"].values() if "href" in f)
    slides = []
    for sid in deck["order"]:
        html = (PROJ / "slides" / f"{sid}.html").read_text(encoding="utf-8").strip()
        for blob, arq in FIGURAS.items():
            html = html.replace(f"/_blob/{blob}", f"../figures/{arq}")
        slides.append(f'<div class="palco">{html}</div>')
    pagina = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{deck["title"]}</title>
{fontes}
<style>{BASE_CSS}
{css}</style>
</head>
<body>
{chr(10).join(slides)}
<script>{ESCALA_JS}</script>
</body>
</html>
"""
    (AQUI / "apresentacao.html").write_text(pagina, encoding="utf-8")
    print(f"apresentacao.html gerado com {len(slides)} slides")


if __name__ == "__main__":
    main()

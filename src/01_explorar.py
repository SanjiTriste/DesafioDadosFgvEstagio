import json
import re
from collections import Counter
from pathlib import Path

PASTA = Path(__file__).resolve().parent.parent

with open(PASTA / "dados" / "noticias_brutas.json", encoding="utf-8") as f:
    noticias = json.load(f)

print("Total de notícias:", len(noticias))

nulas = [n["id"] for n in noticias if n["categoria"] is None]
print("\nCategoria nula:", len(nulas), nulas)
print(Counter(n["categoria"] for n in noticias if n["categoria"]))
print("\nFontes:", Counter(n["fonte"] for n in noticias))

print("\nTítulos repetidos:")
contagem = Counter(n["titulo"] for n in noticias)
for n in noticias:
    if contagem[n["titulo"]] > 1:
        print(n["id"], n["fonte"], "|", n["titulo"])

textos = [n["texto"] for n in noticias]
print("\nCom tag HTML:", sum(bool(re.search(r"<[^>]+>", t)) for t in textos))
tags = Counter()
for t in textos:
    tags.update(re.findall(r"<([a-zA-Z]+)", t))
print("Tags:", dict(tags))
print("Com <script>:", sum("<script" in t for t in textos))
print("Com comentário <!-- -->:", sum("<!--" in t for t in textos))

entidades = Counter()
for t in textos:
    entidades.update(re.findall(r"&(?:[a-zA-Z]+|#\d+);", t))
print("\nCom entidade HTML:", sum(bool(re.search(r"&(?:[a-zA-Z]+|#\d+);", t)) for t in textos))
print(entidades.most_common(15))

print("\nTextos mais curtos:")
for n in sorted(noticias, key=lambda n: len(n["texto"]))[:3]:
    print(n["id"], len(n["texto"]), repr(n["texto"][:60]))

print("\nRodapés:")
for frase in ["Leia tamb", "Fonte:", "Compartilhe", "Publicidade", "Receba as not",
              "Todos os direitos", "dataLayer"]:
    print(frase, sum(frase in t for t in textos))

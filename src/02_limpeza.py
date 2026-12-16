import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, Comment

PASTA = Path(__file__).resolve().parent.parent

# linhas que não fazem parte da notícia (data no topo e rodapé do site)
LIXO = [
    r"^Por Reda[cç][aã]o \|",
    r"^(Atualizado|Publicado) em",
    r"^\[?\d{2}/\d{2}/\d{4}",
    r"^Leia tamb[eé]m",
    r"^Fonte:",
    r"^Compartilhe",
    r"^Publicidade",
    r"^Receba as not",
    r"^Todos os direitos",
]


def limpar(html):
    sopa = BeautifulSoup(html, "html.parser")

    for tag in sopa.find_all("script"):
        tag.decompose()
    for c in sopa.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for tag in sopa.find_all("div", class_="rodape"):
        tag.decompose()

    # p e br separam parágrafos, o resto (a, strong, em...) fica na mesma linha
    for tag in sopa.find_all(["p", "br", "div"]):
        tag.insert_before("\n")
        tag.insert_after("\n")

    texto = sopa.get_text().replace("\xa0", " ")

    linhas = []
    for linha in texto.split("\n"):
        linha = " ".join(linha.split())
        if linha and not any(re.match(p, linha) for p in LIXO):
            linhas.append(linha)
    return " ".join(linhas)


with open(PASTA / "dados" / "noticias_brutas.json", encoding="utf-8") as f:
    noticias = json.load(f)

limpas = []
vistos = {}
for n in sorted(noticias, key=lambda n: n["fonte"].startswith("Replicado")):
    texto = limpar(n["texto"])
    motivo = None
    if len(texto.split()) < 10:
        motivo = "texto vazio"
    elif (n["titulo"], texto) in vistos:
        motivo = f"duplicada do id {vistos[(n['titulo'], texto)]}"
    else:
        vistos[(n["titulo"], texto)] = n["id"]

    limpas.append({
        "id": n["id"],
        "titulo": n["titulo"].strip(),
        "texto": texto,
        "categoria": n["categoria"],
        "data": n["data"],
        "fonte": n["fonte"].replace("Replicado de ", ""),
        "usar": motivo is None,
        "motivo_exclusao": motivo,
    })

limpas.sort(key=lambda n: n["id"])
with open(PASTA / "dados" / "noticias_limpas.json", "w", encoding="utf-8") as f:
    json.dump(limpas, f, ensure_ascii=False, indent=2)

print("Notícias:", len(limpas))
print("Usadas:", sum(n["usar"] for n in limpas))
for n in limpas:
    if not n["usar"]:
        print("  fora:", n["id"], "-", n["motivo_exclusao"])

sobrou = [n["id"] for n in limpas if re.search(r"<|&#?\w+;|dataLayer", n["texto"])]
print("Ainda com HTML:", sobrou)

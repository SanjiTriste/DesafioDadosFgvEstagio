import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

PASTA = Path(__file__).resolve().parent.parent
MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def carregar_noticias():
    with open(PASTA / "dados" / "noticias_limpas.json", encoding="utf-8") as f:
        noticias = json.load(f)
    return [n for n in noticias if n["usar"]]


def juntar_titulo_texto(n):
    return n["titulo"] + ". " + n["texto"]


STOPWORDS = """a ao aos as com como da das de do dos e em entre era essa esse esta este
foi ha isso ja mais mas mesmo na nas no nos o os ou para pela pelas pelo pelos por que
se sem ser sera sobre sua suas seu seus tambem tem uma um umas uns""".split()


def tfidf():
    return TfidfVectorizer(strip_accents="unicode", stop_words=STOPWORDS,
                           ngram_range=(1, 2), sublinear_tf=True)

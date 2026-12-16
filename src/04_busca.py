import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from comum import MODELO, PASTA, carregar_noticias

vetores = np.load(PASTA / "dados" / "embeddings.npy")
with open(PASTA / "dados" / "embeddings_ids.json") as f:
    ids = json.load(f)
noticias = {n["id"]: n for n in carregar_noticias()}
modelo = SentenceTransformer(MODELO, device="cpu")


def buscar(consulta, k=3):
    q = modelo.encode(consulta, normalize_embeddings=True)
    scores = vetores @ q  # como os vetores estão normalizados, isso é o cosseno
    melhores = np.argsort(scores)[::-1][:k]
    return [(noticias[ids[i]], scores[i]) for i in melhores]


consultas = sys.argv[1:] or [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "pressão dos salários sobre os preços",
]

saida = []
for consulta in consultas:
    saida.append(f'Consulta: "{consulta}"')
    for n, score in buscar(consulta):
        saida.append(f"  {score:.3f} | id {n['id']} | {n['titulo']} ({n['categoria'] or 'sem categoria'})")
    saida.append("")

print("\n".join(saida))

if not sys.argv[1:]:
    (PASTA / "resultados").mkdir(exist_ok=True)
    (PASTA / "resultados" / "busca.txt").write_text("\n".join(saida), encoding="utf-8")

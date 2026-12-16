import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from comum import PASTA, carregar_noticias, juntar_titulo_texto, tfidf

# comparo TF-IDF com os embeddings da etapa 2 usando a mesma validação da etapa 4
vetores = np.load(PASTA / "dados" / "embeddings.npy")
with open(PASTA / "dados" / "embeddings_ids.json") as f:
    ids = json.load(f)
linha = {id_: i for i, id_ in enumerate(ids)}

rotuladas = [n for n in carregar_noticias() if n["categoria"]]
y = [n["categoria"] for n in rotuladas]
X_texto = [juntar_titulo_texto(n) for n in rotuladas]
X_emb = np.array([vetores[linha[n["id"]]] for n in rotuladas])

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
testes = {
    "TF-IDF": (make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)), X_texto),
    "Embeddings": (LogisticRegression(C=10, max_iter=2000), X_emb),
}

saida = []
for nome, (modelo, X) in testes.items():
    res = cross_validate(modelo, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
    saida.append(f"{nome}: acurácia {res['test_accuracy'].mean():.3f} (dp {res['test_accuracy'].std():.3f}) | "
                 f"F1-macro {res['test_f1_macro'].mean():.3f} (dp {res['test_f1_macro'].std():.3f})")

print("\n".join(saida))
(PASTA / "resultados").mkdir(exist_ok=True)
(PASTA / "resultados" / "bonus.txt").write_text("\n".join(saida), encoding="utf-8")

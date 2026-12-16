import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from comum import PASTA, carregar_noticias, juntar_titulo_texto, tfidf

df = pd.DataFrame(carregar_noticias())
df["texto_modelo"] = df.apply(juntar_titulo_texto, axis=1)

treino = df[df["categoria"].notna()]
prever = df[df["categoria"].isna()].copy()
X, y = treino["texto_modelo"], treino["categoria"]

print("Rotuladas:", len(treino), "| sem categoria:", len(prever))
print(y.value_counts(), "\n")

modelos = {
    "baseline": DummyClassifier(strategy="most_frequent"),
    "naive bayes (alpha=1, padrão)": MultinomialNB(),
    "naive bayes (alpha=0.1)": MultinomialNB(alpha=0.1),
    "regressão logística (C=1, padrão)": LogisticRegression(max_iter=2000),
    "regressão logística (C=10)": LogisticRegression(C=10, max_iter=2000),
    "svm linear": LinearSVC(),
}

# poucos dados, então repito a validação cruzada várias vezes
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
linhas = []
for nome, clf in modelos.items():
    res = cross_validate(make_pipeline(tfidf(), clf), X, y, cv=cv,
                         scoring=["accuracy", "f1_macro"])
    linhas.append([nome, res["test_accuracy"].mean(), res["test_accuracy"].std(),
                   res["test_f1_macro"].mean(), res["test_f1_macro"].std()])

resultado = pd.DataFrame(linhas, columns=["modelo", "acuracia", "acuracia_dp", "f1_macro", "f1_macro_dp"])
print(resultado.round(3).to_string(index=False))

# análise de erros com leave-one-out
modelo = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000))
pred = cross_val_predict(modelo, X, y, cv=LeaveOneOut())
print("\n" + classification_report(y, pred, digits=3))

classes = sorted(y.unique())
matriz = pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=classes,
                      columns=[c[:10] for c in classes])
print(matriz.to_string())

print("\nErros:")
for (_, n), p in zip(treino.iterrows(), pred):
    if n["categoria"] != p:
        print(f"  id {n['id']}: era {n['categoria']}, previu {p} | {n['titulo']}")

# treina com tudo e prevê as que não têm categoria
modelo.fit(X, y)
probs = modelo.predict_proba(prever["texto_modelo"])
ordem = np.argsort(probs, axis=1)[:, ::-1]
prever["categoria_prevista"] = modelo.classes_[ordem[:, 0]]
prever["prob"] = probs.max(axis=1).round(2)
prever["segunda_opcao"] = modelo.classes_[ordem[:, 1]]

prever[["id", "categoria_prevista"]].to_csv(PASTA / "previsoes.csv", index=False)
(PASTA / "resultados").mkdir(exist_ok=True)
prever[["id", "titulo", "categoria_prevista", "prob", "segunda_opcao"]].to_csv(
    PASTA / "resultados" / "previsoes_detalhadas.csv", index=False)
resultado.to_csv(PASTA / "resultados" / "comparacao_modelos.csv", index=False)

print("\nPrevisões:")
print(prever[["id", "categoria_prevista", "prob", "segunda_opcao"]].to_string(index=False))

# palavras com mais peso em cada categoria
palavras = modelo[0].get_feature_names_out()
print("\nPalavras mais importantes:")
for i, c in enumerate(modelo[1].classes_):
    print(" ", c, ":", ", ".join(palavras[np.argsort(modelo[1].coef_[i])[::-1][:8]]))

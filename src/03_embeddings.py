import json

import numpy as np
from sentence_transformers import SentenceTransformer

from comum import MODELO, PASTA, carregar_noticias, juntar_titulo_texto

noticias = carregar_noticias()
textos = [juntar_titulo_texto(n) for n in noticias]

modelo = SentenceTransformer(MODELO, device="cpu")
modelo.max_seq_length = 256  # o padrão é 128 e algumas notícias passam disso

tamanhos = [len(modelo.tokenizer(t)["input_ids"]) for t in textos]
print("Tokens por texto: mínimo", min(tamanhos), "máximo", max(tamanhos))

vetores = modelo.encode(textos, normalize_embeddings=True, show_progress_bar=True)

np.save(PASTA / "dados" / "embeddings.npy", vetores)
with open(PASTA / "dados" / "embeddings_ids.json", "w") as f:
    json.dump([n["id"] for n in noticias], f)

print("Embeddings:", vetores.shape)

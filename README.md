# Desafio Técnico - Estágio em Ciência de Dados (FGV IBRE)

Busca semântica e classificação de temas para as 63 notícias de `dados/noticias_brutas.json`.

## Como rodar

Usei Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/01_explorar.py       # só olha os dados brutos
python src/02_limpeza.py        # etapa 1 -> dados/noticias_limpas.json
python src/03_embeddings.py     # etapa 2 -> dados/embeddings.npy
python src/04_busca.py          # etapa 3 -> resultados/busca.txt
python src/05_classificacao.py  # etapa 4 -> previsoes.csv
python src/06_bonus_embeddings_classificacao.py   # bônus -> resultados/bonus.txt
```

No Linux ou no Mac, o comando de ativar é `source .venv/bin/activate`.

Para fazer uma busca com outra frase: `python src/04_busca.py "inflação de alimentos"`.

O `pip install` também instala o PyTorch, que é grande (no Linux pode passar de 2 GB). Na primeira vez, o `03_embeddings.py` baixa o modelo do Hugging Face (uns 470 MB). Não precisa de chave nem de API paga. Não subi os embeddings para o repositório porque eles são gerados de novo em poucos segundos.

## Etapa 1 - Limpeza

Antes de limpar, rodei o `01_explorar.py` e li vários textos à mão para ver o que tinha neles. Encontrei:

- **HTML em todos os 63 textos**: `<p>`, `<br>`, `<a>`, `<strong>`, `<em>`, `<span>` e `<div>`.
- **`<script>` em 11 textos** (código de rastreamento `dataLayer.push`) e **comentários `<!-- -->` em 12**.
- **Entidades HTML em 54 textos.** O mesmo acento aparece de jeitos diferentes: o "ç", por exemplo, aparece como `&ccedil;` (147 vezes), como `&#231;` (60 vezes) e direto no texto. Também tem muito `&nbsp;`.
- **Data no começo do texto** em sete formatos diferentes ("Por Redação | 1 de novembro de 2024", "Atualizado em 2024-09-27 16:50:00", "[20/03/2024 14:40]" etc.). Essa informação já está no campo `data`.
- **Rodapé do site**: "Leia também" (34 textos), "Fonte:" (30), "Compartilhe" (7), "Todos os direitos reservados" (7), newsletter (4) e "Publicidade" (4).
- **Espaços sobrando** no meio das frases.
- **Duas notícias repetidas**: 9 e 52, e 32 e 55, com o mesmo título e o mesmo texto depois da limpeza (o HTML muda um pouco, por exemplo no cabeçalho de data). Em cada par, uma tem a fonte "Replicado de ...".
- **Uma notícia sem conteúdo**: a 47 ("Nota curta"), cujo texto é só "Dólar.", com fonte "Desconhecida" e sem categoria.

O que fiz no `02_limpeza.py`:

1. Usei o BeautifulSoup para tirar os `<script>`, os comentários e as `<div class="rodape">`. O BeautifulSoup já converte as entidades (`&ccedil;` vira "ç").
2. `<p>`, `<br>` e `<div>` viram quebra de linha. As tags de dentro da frase (`<a>`, `<strong>`...) só somem. Na primeira tentativa eu quebrava a linha em toda tag, e frases como "Segundo o IBGE, o setor..." ficavam cortadas no meio.
3. Removi as linhas de data e de rodapé com expressões regulares. O "Leia também" era o pior caso, porque sempre traz manchetes de outras notícias ("Dólar tem semana de forte oscilação...") que iam atrapalhar a busca.
4. Normalizei os espaços e juntei cada notícia em um parágrafo só.
5. Nas notícias repetidas, mantive a original (9 e 55) e tirei a réplica (52 e 32). Também tirei a 47. Não apaguei essas notícias do arquivo: elas ficam com `"usar": false` e o motivo em `motivo_exclusao`. As outras etapas usam as 60 restantes.

Tirei as repetidas porque, na busca, a mesma notícia apareceria duas vezes no top 3. Na classificação, uma cópia podia cair no treino e a outra no teste, e o modelo acertaria só por já ter visto o texto.

No fim do script, confiro se sobrou algum `<`, entidade (nomeada ou numérica) ou `dataLayer` nos textos. Não sobrou nenhum.

## Etapa 2 - Embeddings

Usei o modelo `paraphrase-multilingual-MiniLM-L12-v2`, por três motivos:

- **Português**: ele é multilíngue. Os modelos mais conhecidos, como o `all-MiniLM-L6-v2`, são treinados em inglês.
- **Tipo de tarefa**: foi treinado para dizer se duas frases têm o mesmo sentido, que é o que a busca precisa.
- **Leveza**: os vetores têm 384 dimensões, e ele roda em CPU, então funciona em qualquer máquina.

O texto que entra no modelo é título + texto limpo. Os vetores são normalizados, então o produto escalar entre eles já é a similaridade de cosseno. O limite padrão do modelo é de 128 tokens, e algumas notícias passam disso, então aumentei para 256 para não cortar o final.

Também pensei no `multilingual-e5-small`, que costuma ser melhor em busca, mas ele precisa dos prefixos "query:" e "passage:". Para 60 notícias, preferi o mais simples.

## Etapa 3 - Busca semântica

O `04_busca.py` transforma a consulta em vetor com o mesmo modelo, calcula o cosseno com as 60 notícias e mostra as 3 maiores.

Saída do `python src/04_busca.py` (score = similaridade de cosseno):

```
Consulta: "déficit fiscal e endividamento do governo"
  0.777 | id 1 | Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses (Contas Públicas)
  0.758 | id 40 | Governo central tem déficit primário de R$ 18,4 bilhões em maio (Contas Públicas)
  0.738 | id 60 | Dívida bruta do governo geral sobe para 78,1% do PIB (sem categoria)

Consulta: "queda da atividade industrial"
  0.713 | id 63 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged (Mercado de Trabalho)
  0.605 | id 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas (Atividade Econômica)
  0.564 | id 41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra (sem categoria)

Consulta: "valorização do dólar e impacto nas exportações"
  0.596 | id 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior (sem categoria)
  0.551 | id 6 | Real tem a maior desvalorização entre moedas emergentes em 2024 (Setor Externo e Câmbio)
  0.545 | id 38 | Importações de bens de capital caem 5% e refletem juros elevados (Setor Externo e Câmbio)

Consulta: "pressão dos salários sobre os preços"
  0.590 | id 23 | Reajustes salariais em negociações coletivas superam a inflação pelo décimo mês seguido (Mercado de Trabalho)
  0.557 | id 41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra (sem categoria)
  0.548 | id 20 | Inflação de serviços segue resistente e preocupa analistas (Inflação)
```

**Déficit fiscal**: foi a melhor. Os três resultados são sobre contas públicas (juros da dívida, déficit primário e dívida bruta), e os scores são os mais altos (acima de 0,73). A notícia 60 nem tem categoria e mesmo assim apareceu.

**Queda da atividade industrial**: duas de três fazem sentido. A 48 (produção industrial caiu) é a resposta mais direta, mas ficou em segundo. Em primeiro veio a 63, que é sobre a indústria fechando vagas, o que também é queda da indústria, só que vista pelo emprego. A terceira (INCC, custo da construção) não tem a ver: o modelo provavelmente ligou "construção" a "indústria". O score dela (0,564) já é bem mais baixo.

**Dólar e exportações**: o modelo entendeu bem a parte do dólar. A 22 fala do dólar subindo, e a 6 fala do real caindo, que é a mesma coisa dita ao contrário, sem usar a palavra "valorização". Mas nenhuma das três fala de exportações. A 38 é sobre importações. As notícias de exportação (petróleo, carne, balança comercial) não falam de câmbio, então o modelo teve que escolher um dos dois assuntos e ficou com o dólar. Como nenhuma notícia do acervo junta os dois temas, eu acho o resultado razoável.

**Minha consulta, "pressão dos salários sobre os preços"**: escolhi essa porque é um tema que fica entre duas categorias (Mercado de Trabalho e Inflação) e porque eu queria ver se o modelo acharia notícias que falam disso com outras palavras. Funcionou: os três resultados são relevantes e vêm de três categorias diferentes. A 23 fala de reajustes acima da inflação, a 41 de custo da construção puxado pela mão de obra, e a 20 de inflação de serviços ligada ao mercado de trabalho aquecido. Nenhuma usa a frase "pressão dos salários". Aqui a busca semântica faz algo que a classificação não faz, porque não fica presa a uma categoria.

De forma geral, os scores só servem para comparar resultados da mesma consulta. Uma consulta mais específica (déficit fiscal) dá scores mais altos que uma mais aberta, então eu não usaria um corte fixo do tipo "acima de 0,6 é relevante".

## Etapa 4 - Classificação

Depois de tirar as repetidas, sobraram 48 notícias com categoria, 8 de cada uma das 6 categorias, e 12 sem categoria para prever. No bruto são 13 sem categoria, mas a 47 só tem a palavra "Dólar." e ficou de fora na etapa 1, então ela não aparece no `previsoes.csv`.

**Texto**: TF-IDF sobre título + texto, sem acentos, com uma lista pequena de stopwords e com palavras sozinhas e pares de palavras (para pegar "banco central", "déficit primário").

**Validação**: com só 48 notícias, separar um conjunto de teste deixaria 1 ou 2 notícias de cada categoria, e o resultado dependeria muito da sorte. Por isso usei validação cruzada estratificada com 5 partes, repetida 20 vezes com sorteios diferentes, e reporto a média e o desvio padrão. O TF-IDF fica dentro do pipeline, então em cada rodada ele só aprende com a parte de treino. Para ver os erros um por um, usei leave-one-out: cada notícia é prevista por um modelo treinado com as outras 47.

**Métricas**: usei a acurácia e o F1-macro. O F1-macro dá o mesmo peso para cada categoria, então ele mostra se o modelo vai mal em alguma delas. Também coloquei um baseline que sempre chuta a mesma categoria, para ter com o que comparar.

| Modelo | Acurácia | F1-macro |
|---|---|---|
| Regressão logística (C=10) | 0,782 (± 0,126) | 0,757 (± 0,143) |
| SVM linear | 0,780 (± 0,126) | 0,752 (± 0,143) |
| Naive Bayes (alpha=0,1) | 0,772 (± 0,130) | 0,742 (± 0,146) |
| Regressão logística (C=1, padrão) | 0,709 (± 0,125) | 0,685 (± 0,138) |
| Naive Bayes (alpha=1, padrão) | 0,694 (± 0,120) | 0,672 (± 0,133) |
| Baseline | 0,104 | 0,032 |

Todos ficam bem acima do baseline. Sobre os parâmetros: com o valor padrão, a regressão logística e o Naive Bayes regularizam demais para um conjunto tão pequeno. Por isso testei um valor menos regularizado para cada um (C=10 e alpha=0,1), e os dois melhoraram uns 7 pontos. Deixei as duas versões na tabela para ficar claro de onde veio essa escolha. Como escolhi os valores olhando para essa mesma validação, o resultado de 0,78 pode estar um pouco otimista. Não testei mais valores para não piorar isso.

Entre os três melhores, a diferença (0,01) é bem menor que o desvio (cerca de 0,13), então considero que estão empatados. Escolhi a regressão logística porque ela também dá a probabilidade de cada categoria.

Resultado por categoria no leave-one-out (acurácia de 0,771):

| Categoria | Precisão | Recall | F1 |
|---|---|---|---|
| Política Monetária | 0,889 | 1,000 | 0,941 |
| Contas Públicas | 1,000 | 0,750 | 0,857 |
| Setor Externo e Câmbio | 1,000 | 0,750 | 0,857 |
| Inflação | 0,778 | 0,875 | 0,824 |
| Mercado de Trabalho | 0,600 | 0,750 | 0,667 |
| Atividade Econômica | 0,500 | 0,500 | 0,500 |

### Onde ele erra

Foram 11 erros em 48:

- **Atividade Econômica** é a pior categoria. Ela fala de PIB, indústria e serviços e mistura palavras de todas as outras. Por exemplo, "Volume de serviços sobe 0,5%" (55) foi classificada como Mercado de Trabalho, e "Produção industrial recua" (48), como Inflação.
- **Algumas notícias estão no meio de dois temas.** "Reajustes salariais superam a inflação" (23) é de Mercado de Trabalho, mas fala de inflação o tempo todo. O IBC-Br (43) é de Atividade, mas quem divulga é o Banco Central, então o modelo foi para Política Monetária.
- **Números entram como palavra.** Entre as palavras mais fortes de Política Monetária estão "50" e "10", que vêm da Selic de 10,50%. O modelo decorou esse número, e isso não funcionaria com notícias de outro ano.
- **Política Monetária** é a mais fácil (acertou todas), porque tem palavras só dela: Selic, Copom.

### Previsões

Estão no `previsoes.csv`. Em `resultados/previsoes_detalhadas.csv` tem também a probabilidade e a segunda opção. Para conferir, li as 12 notícias e anotei a categoria que eu daria:

| id | Notícia | Previsão | Prob. | Eu daria |
|---|---|---|---|---|
| 4 | Vendas no varejo avançam | Atividade Econômica | 0,25 | igual |
| 16 | Juros futuros sobem após fala do BC | Política Monetária | 0,55 | igual |
| 22 | Dólar fecha acima de R$ 5,50 | Setor Externo e Câmbio | 0,32 | igual |
| 27 | Tesouro capta R$ 31 bilhões | Contas Públicas | 0,39 | igual |
| 29 | Trabalhadores por aplicativo | Mercado de Trabalho | 0,39 | igual |
| 31 | Confiança do comércio cai | Inflação | 0,27 | Atividade Econômica |
| 33 | Desocupação cai para 6,6% | Mercado de Trabalho | 0,44 | igual |
| 37 | Fed mantém juros, Copom avalia | Política Monetária | 0,53 | igual |
| 41 | INCC-M sobe 0,62% | Inflação | 0,40 | igual |
| 42 | IPA agropecuário recua | Inflação | 0,39 | igual |
| 60 | Dívida bruta sobe para 78,1% do PIB | Contas Públicas | 0,35 | igual |
| 61 | BC faz leilão de US$ 2 bilhões | Setor Externo e Câmbio | 0,38 | dúvida (câmbio ou política monetária) |

**Quanto confio**: mais ou menos. Pela validação, o modelo acerta perto de 3 em cada 4, então eu esperava de 2 a 3 erros nas 12. Achei 1 erro claro (31) e 1 caso em dúvida (61). As probabilidades são baixas (de 0,25 a 0,55, quando o chute seria 0,17), então eu não usaria esses números como confiança de verdade. Elas servem mais para ordenar as previsões. Eu revisaria à mão as que ficaram com a segunda opção muito perto da primeira (4 e 31, com diferença menor que 0,1) e a 61, que eu mesmo achei ambígua.

## Bônus

O `06_bonus_embeddings_classificacao.py` testa a mesma regressão logística usando os embeddings da etapa 2 no lugar do TF-IDF, com a mesma validação.

```
TF-IDF: acurácia 0.782 (dp 0.126) | F1-macro 0.757 (dp 0.143)
Embeddings: acurácia 0.847 (dp 0.106) | F1-macro 0.818 (dp 0.124)
```

Os embeddings foram melhores na média (F1-macro de 0,818 contra 0,757). Como as duas versões usam exatamente as mesmas 100 divisões, comparei divisão por divisão: os embeddings ganharam em 57, empataram em 11 e perderam em 32. Então existe uma vantagem, mas não é tão grande quanto a média sugere.

Faz sentido que os embeddings ajudem: eles sabem que "desocupação" e "desemprego" querem dizer quase a mesma coisa, enquanto para o TF-IDF são palavras diferentes. Com só 48 notícias, isso pesa. Mesmo assim, o `previsoes.csv` usa o TF-IDF, porque é o que o enunciado pede para a etapa 4.

## Avaliação

**O que funcionou**
- Olhar os dados antes de limpar. Quase todas as decisões vieram do `01_explorar.py`.
- Tirar o "Leia também" e as notícias repetidas antes da busca.
- A busca semântica, que achou notícias relacionadas mesmo quando elas usam outras palavras (o real caindo para "valorização do dólar", reajuste de mão de obra para "pressão dos salários").
- Validação repetida com baseline, para não confiar em um número só.

**O que não funcionou tão bem**
- A categoria Atividade Econômica, que é ampla demais.
- O modelo pegando números como se fossem palavras do tema.
- As probabilidades, que são baixas e não dá para usar como confiança.
- Na busca por "queda da atividade industrial", a notícia mais direta ficou em segundo, e a terceira (custo da construção) não tinha a ver.

**O que eu faria com mais tempo**
- Trocar os números por um marcador (tipo `<NUM>`) no TF-IDF e ver se melhora.
- Conseguir mais notícias rotuladas. 8 por categoria é muito pouco.
- Ver se faz sentido uma notícia ter mais de uma categoria, já que vários erros são de notícias que ficam entre dois temas.
- Para a busca, montar algumas perguntas com a resposta certa e medir quantas vezes ela aparece no top 3, e testar outros modelos de embeddings.
- Testar a classificação com embeddings mais a fundo, já que no bônus eles foram um pouco melhores que o TF-IDF.

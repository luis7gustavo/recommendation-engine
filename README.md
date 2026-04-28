# Product Recommendation Engine

> Sistema de recomendação híbrido para MovieLens combinando popularidade, filtragem colaborativa, filtragem por conteúdo, fatoração de matriz e ranking híbrido.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Status](https://img.shields.io/badge/Status-Portfolio%20Ready-brightgreen)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Recommender-orange)
![App](https://img.shields.io/badge/App-Streamlit-red)

---

## Visão Geral

Este projeto constrói um recomendador de filmes com foco em engenharia de machine learning e avaliação de ranking. O pipeline baixa o MovieLens, valida os dados, treina modelos individuais, combina scores em um recomendador híbrido e gera recomendações explicáveis.

Modelos comparados:

- `PopularityBaseline`: ranking global por média bayesiana.
- `CollaborativeCF`: filtragem colaborativa user-based.
- `ContentBased`: similaridade por gêneros com TF-IDF.
- `SVD`: fatoração de matriz com fallback NumPy.
- `Hybrid`: combinação ponderada de CF, conteúdo e SVD.

---

## Problema De Negócio

Produtos digitais usam recomendação para aumentar descoberta, retenção e conversão. O desafio é equilibrar precisão, diversidade, explicabilidade e cold start.

Este projeto responde:

- Um híbrido melhora o ranking em relação ao baseline de popularidade?
- Qual modelo performa melhor em previsão de nota?
- Como lidar com usuários novos sem histórico?
- Como explicar uma recomendação para o usuário final?

---

## Dataset

Fonte: MovieLens.

Na validação executada nesta finalização:

| Métrica | Valor |
|---|---:|
| Ratings | 100.836 |
| Usuários | 610 |
| Filmes avaliados | 9.724 |
| Esparsidade da matriz | 98,3% |

---

## Metodologia

1. Baixar ou carregar MovieLens.
2. Validar schema, escala de ratings e esparsidade.
3. Processar dados e fazer split treino/teste 80/20.
4. Treinar filtragem colaborativa user-based.
5. Treinar recomendador content-based com TF-IDF de gêneros.
6. Treinar SVD; se `scikit-surprise` não estiver instalado, usar fallback NumPy.
7. Combinar modelos em recomendador híbrido.
8. Avaliar RMSE/MAE e Precision@K, Recall@K, F1@K e NDCG@K.

Os pesos do híbrido (`alpha=0.4`, `beta=0.2`, `gamma=0.4`) foram ajustados manualmente para equilibrar CF, conteúdo e SVD. A otimização sistemática desses pesos é um próximo passo natural.

---

## Baseline

O baseline principal é `PopularityBaseline`, que recomenda os filmes com melhor média bayesiana global, excluindo itens já avaliados pelo usuário.

Esse baseline é forte porque, em recomendação, popularidade costuma ser uma referência simples e operacionalmente difícil de bater em amostras pequenas.

---

## Resultados

Comando validado:

```bash
python main.py --no-plots --k 10 --eval-users 20 --candidate-limit 500
```

Essa execução usa 20 usuários amostrados e limita o ranking a 500 candidatos populares para manter a validação local rápida. Não é benchmark exaustivo, mas valida o pipeline ponta a ponta.

| Modelo | Precision@10 | Recall@10 | F1@10 | NDCG@10 | RMSE | MAE |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.090 | 0.0579 | 0.0582 | 0.1488 | - | - |
| PopularityBaseline | 0.100 | 0.0614 | 0.0591 | 0.1081 | - | - |
| SVD | 0.065 | 0.0499 | 0.0487 | 0.0755 | 0.9309 | 0.7179 |
| CollaborativeCF | 0.030 | 0.0228 | 0.0198 | 0.0359 | 0.8540 | 0.6388 |
| ContentBased | 0.000 | 0.0000 | 0.0000 | 0.0000 | - | - |

Interpretação:

- O híbrido teve o melhor `NDCG@10`, indicando melhor ordenação dos itens relevantes no topo.
- O baseline de popularidade ainda foi competitivo em Precision@10 e Recall@10.
- CollaborativeCF teve melhor RMSE/MAE entre os modelos que preveem rating nesta amostra.
- O `ContentBased` zerou Precision/Recall/F1/NDCG porque, neste setup rápido com candidatos limitados, gênero por si só é pouco granular e não recuperou itens relevantes no top 10. Isso é esperado para um content-based simples em MovieLens quando ele usa apenas gêneros.

---

## Exemplo De Recomendação

Para o usuário 1, a execução validada recomendou como primeiro item:

```text
Lord of the Rings: The Return of the King, The (2003)
```

Explicação gerada:

```text
Usuários similares avaliaram bem o filme; o filme compartilha gêneros com itens apreciados; o perfil latente do usuário também se alinha ao item.
```

---

## Estrutura

```text
recommendation-engine-fixed/
|-- app/
|   `-- streamlit_app.py
|-- data/
|-- models/
|-- notebooks/
|-- outputs/
|-- src/
|-- main.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

---

## Como Rodar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py --no-plots --k 10 --eval-users 20 --candidate-limit 500
```

Para abrir o app:

```bash
streamlit run app/streamlit_app.py
```

Para avaliação mais completa, aumente `--eval-users` e `--candidate-limit`, sabendo que o ranking híbrido fica mais lento quanto maior for o conjunto de candidatos.

---

## Limitações

- A avaliação rápida usa amostra de usuários e limite de candidatos.
- O híbrido ainda precisa de otimização vetorizada para avaliar o catálogo completo com velocidade.
- O app depende de artefatos gerados por `python main.py`.
- `scikit-surprise` é opcional; o projeto usa fallback NumPy quando a biblioteca não está instalada.

---

## Próximos Passos

- Vetorizar o ranking do híbrido para avaliação completa do catálogo.
- Otimizar os pesos do híbrido com busca sistemática.
- Adicionar métricas de diversidade e cobertura.
- Adicionar implicit feedback, como cliques ou visualizações.
- Preparar uma API de inferência para servir recomendações.

---

## Autor

Luis Gustavo  
GitHub: https://github.com/luis7gustavo

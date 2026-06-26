# Quest 2 — Caçando Spam: Classificação de Texto com Machine Learning

## Objetivo

Nesta quest você vai construir um classificador capaz de distinguir mensagens de spam de mensagens legítimas. O processo passa por todas as etapas de um projeto real de Machine Learning: carregar e entender os dados, pré-processá-los, transformar texto em números e, por fim, treinar e avaliar um modelo de Regressão Logística.

Ao final, você terá um pipeline funcional e entenderá por que cada etapa existe.

---

## Dataset

Você vai usar o **SMS Spam Collection**, um dataset público com ~5.500 mensagens SMS classificadas como `ham` (legítima) ou `spam`.

**Download:** [https://archive.ics.uci.edu/dataset/228/sms+spam+collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
**Download Alternativo:** [https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

O arquivo `SMSSpamCollection` é um TSV (valores separados por tab) sem cabeçalho, com duas colunas: a classe (`ham`/`spam`) e o texto da mensagem.

---

## Parte 1 — Carregamento e Exploração

**Objetivos:** carregar os dados com `pandas` e entender o que você está trabalhando.

1. Importe `pandas` e carregue o arquivo com `pd.read_csv`, usando `sep='\t'` e `names=['label', 'text']`.
2. Inspecione o dataset: use `.head()`, `.shape` e `.info()`.
3. Conte quantas mensagens existem de cada classe com `.value_counts()`.

> **Pergunta:** Se um modelo simplesmente chutasse `ham` para toda mensagem, qual seria a sua acurácia? Isso seria um bom modelo? Guarde esse valor como um *baseline*.

---

## Parte 2 — Análise Exploratória (EDA)

**Objetivo:** encontrar padrões no texto antes de treinar qualquer modelo.

1. Crie uma nova coluna `length` com o tamanho de cada mensagem (`str.len()`).
2. Compare o comprimento médio de mensagens `spam` vs. `ham`. O que você observa?
3. Liste as 15 palavras mais frequentes em cada classe. Que diferenças você encontra?

> **Dica:** Para extrair palavras, use `.str.split()` para quebrar cada mensagem em lista de palavras, depois `explode()` para achatar e `value_counts()` para contar.

---

## Parte 3 — Pré-processamento

**Objetivo:** limpar o texto e preparar os rótulos para o modelo.

1. Converta todo o texto para letras minúsculas.
2. Remova pontuação usando `re.sub(r'[^\w\s]', '', texto)`.
3. Converta a coluna `label` para valores binários: `spam = 1`, `ham = 0`.

> **Pergunta:** Por que é necessário converter as colunas para valores numéricos?

---

## Parte 4 — Vetorização (Bag of Words)

**Objetivo:** transformar texto em uma representação numérica que o modelo consiga processar.

1. Importe `CountVectorizer` e `train_test_split` do `sklearn`.
2. Separe os dados em treino (80%) e teste (20%) com `random_state=42`.
3. Instancie um `CountVectorizer` e ajuste-o **apenas nos dados de treino** (`.fit_transform(X_train)`). Transforme o teste separadamente (`.transform(X_test)`).
4. Inspecione o resultado: qual é o shape da matriz de treino? O que cada dimensão representa?

> **Pergunta:** Por que ajustar só no treino?

---

## Parte 5 — Treinamento e Avaliação

**Objetivo:** treinar o classificador e analisar seus resultados com critério.

1. Importe `LogisticRegression`, `accuracy_score` e `classification_report` do `sklearn`.
2. Instancie `LogisticRegression(max_iter=1000)` e treine com `.fit(X_train, y_train)`.
3. Gere predições no conjunto de teste com `.predict(X_test)`.
4. Avalie com `accuracy_score` e `classification_report`. Anote precisão, recall e F1 para cada classe.
5. Compare a acurácia do modelo com o baseline calculado na Parte 1.

> **Interpretando o modelo:** execute o código abaixo para ver quais palavras o modelo associa mais fortemente a spam. Faz sentido com o que você encontrou na EDA?

```python
feature_names = vectorizer.get_feature_names_out()
coefs = model.coef_[0]

import pandas as pd
top_spam = pd.Series(coefs, index=feature_names).nlargest(15)
print("Palavras mais associadas a spam:\n", top_spam)
```

---

## Entregáveis

- Um Jupyter Notebook (`.ipynb`) com todo o código executado e as células de saída visíveis.
- Responda, em células Markdown no próprio notebook, às perguntas de cada parte.

---

## Dependências

```bash
pip install pandas scikit-learn
```
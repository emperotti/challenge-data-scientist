# API de Monitoramento de Modelos de Machine Learning

Solução do desafio técnico (Neurotech) — API para avaliação de **performance** e **aderência** de um modelo de crédito pré-treinado, construída com **FastAPI + Uvicorn**.

> Solução desenvolvida com auxílio de IA (Claude), conforme proposto no desafio.

## Estrutura

```
monitoring/
├── app/
│   ├── main.py            # API FastAPI (endpoints /performance e /aderencia)
│   └── requirements.txt
├── notebooks/
│   └── avaliacao_api.ipynb  # Chamadas aos 2 endpoints + análise
├── model.pkl              # (do repositório do desafio)
└── batch_records.json     # (do repositório do desafio)
```

## Como executar

```bash
# 1. Criar ambiente
conda create -n monitoring python=3.10 -y
conda activate monitoring

# 2. Instalar dependências (use as versões de ../monitoring/requirements.txt
#    do desafio para garantir compatibilidade com o model.pkl)
pip install -r app/requirements.txt

# 3. Subir a API (a partir da pasta monitoring/)
uvicorn app.main:app --reload
```

Documentação interativa (Swagger): http://127.0.0.1:8000/docs

## Endpoints

### `POST /performance`

Recebe um lote de registros (variáveis do modelo + `REF_DATE` + `TARGET`) e retorna:

- **volumetria**: quantidade de registros por mês (`AAAA-MM`), extraída de `REF_DATE`;
- **auc_roc**: área sob a curva ROC do modelo `model.pkl` no lote.

Body:

```json
{
  "records": [
    { "VAR2": "M", "IDADE": 43.8, "...": "...", "REF_DATE": "2017-03-25 00:00:00+00:00", "TARGET": 1 }
  ]
}
```

Resposta:

```json
{
  "volumetria": { "2017-03": 120, "2017-04": 98 },
  "auc_roc": 0.58,
  "n_registros": 218
}
```

### `POST /aderencia`

Recebe o **caminho local** de um dataset (`.gz`), escora a base com o modelo e calcula a estatística de **Kolmogorov-Smirnov** entre a distribuição de scores dessa base e a da base de Teste (`../datasets/credit_01/test.gz`).

Body:

```json
{ "dataset_path": "../datasets/credit_01/oot.gz" }
```

Resposta:

```json
{
  "dataset_path": "...",
  "ks_statistic": 0.08,
  "ks_p_value": 1.2e-10,
  "n_registros_input": 50000,
  "n_registros_teste": 25000,
  "interpretacao": "..."
}
```

## Decisões técnicas

- **KS (ks_2samp / scipy)** como métrica de aderência, conforme pedido: é não-paramétrico, sensível a qualquer diferença entre CDFs e é a métrica padrão de mercado para drift de score em crédito.
- **Cache em memória** do modelo e dos scores da base de Teste: o custo de escorar o Teste é pago só uma vez, deixando as requisições seguintes rápidas.
- **Nulos → `np.nan`** antes da escoragem (`df.where(pd.notnull(df), np.nan)`), exigência do pipeline do modelo.
- **Colunas `TARGET`/`REF_DATE` removidas** antes do `predict_proba`, pois não são features do modelo.
- **Validações com HTTP 422/404** para payload vazio, colunas ausentes, datas inválidas, lote com uma única classe (AUC indefinida) e dataset inexistente.
- **Pydantic** para schema tipado e documentação automática no Swagger.

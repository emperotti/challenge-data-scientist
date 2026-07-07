"""
API de Monitoramento de Modelos de Machine Learning
====================================================
Desafio Neurotech - Projeto 1: Avaliação de aderência e performance.

Endpoints:
    POST /performance -> volumetria mensal + AUC-ROC do modelo em um lote de registros
    POST /aderencia   -> distância (teste KS) entre a distribuição de scores de uma
                         base fornecida e a base de Teste da modelagem

Execução:
    uvicorn app.main:app --reload
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

import joblib

# ---------------------------------------------------------------------------
# Configuração de caminhos (relativos à raiz do repositório do desafio)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent   # .../monitoring
MODEL_PATH = BASE_DIR / "model.pkl"
TEST_BASE_PATH = BASE_DIR.parent / "datasets" / "credit_01" / "test.gz"

app = FastAPI(
    title="API de Monitoramento de Modelos",
    description=(
        "Avalia performance (AUC-ROC + volumetria mensal) e aderência "
        "(teste de Kolmogorov-Smirnov entre distribuições de score) de um "
        "modelo de crédito pré-treinado."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Carregamento preguiçoso (lazy) e com cache do modelo e da base de Teste
# ---------------------------------------------------------------------------
_model = None
_test_scores: Optional[np.ndarray] = None


def _iter_estimators(obj):
    """Percorre recursivamente todas as estruturas compostas do sklearn
    (Pipeline, ColumnTransformer, FeatureUnion, wrappers) e devolve cada
    estimador encontrado."""
    stack = [obj]
    visited = set()
    while stack:
        est = stack.pop()
        if est is None or id(est) in visited:
            continue
        visited.add(id(est))
        yield est
        if hasattr(est, "steps"):  # Pipeline
            stack.extend(step for _, step in est.steps)
        if hasattr(est, "transformers_"):  # ColumnTransformer ajustado
            stack.extend(
                t for _, t, _ in est.transformers_
                if not isinstance(t, str)  # pula 'drop'/'passthrough'
            )
        if hasattr(est, "transformer_list"):  # FeatureUnion
            stack.extend(t for _, t in est.transformer_list)
        if hasattr(est, "estimator"):  # wrappers (ex.: CalibratedClassifier)
            stack.append(est.estimator)
        if hasattr(est, "base_estimator"):
            stack.append(getattr(est, "base_estimator"))


def _patch_unknown_categories(model) -> int:
    """Faz os encoders do pipeline tolerarem categorias não vistas no treino.
    Necessário para escorar bases futuras (ex.: OOT), que podem conter
    categorias novas — o que, em si, já é um sinal de drift.

    - OneHotEncoder: handle_unknown='ignore' (categoria nova vira tudo zero)
    - OrdinalEncoder: handle_unknown='use_encoded_value' com unknown_value=np.nan

    Retorna o número de encoders ajustados (aparece no log do uvicorn).
    """
    n = 0
    for est in _iter_estimators(model):
        if isinstance(est, OneHotEncoder):
            est.handle_unknown = "ignore"
            n += 1
        elif isinstance(est, OrdinalEncoder):
            est.handle_unknown = "use_encoded_value"
            est.unknown_value = np.nan
            est.dtype = np.float64
            n += 1
    print(f"[monitoring-api] Encoders ajustados p/ tolerar categorias novas: {n}")
    return n


def _known_categories(model) -> Dict[str, set]:
    """Extrai dos encoders do pipeline o mapa {coluna -> categorias vistas no
    treino}, usando as listas de colunas do ColumnTransformer."""
    mapping: Dict[str, set] = {}
    for est in _iter_estimators(model):
        if not hasattr(est, "transformers_"):
            continue
        for _, trans, cols in est.transformers_:
            if isinstance(trans, str):
                continue
            if not isinstance(cols, (list, tuple, np.ndarray)):
                continue
            for sub in _iter_estimators(trans):
                cats = getattr(sub, "categories_", None)
                if cats is not None and len(cats) == len(cols):
                    for col, col_cats in zip(cols, cats):
                        mapping[str(col)] = set(col_cats)
    return mapping


_categories_map: Optional[Dict[str, set]] = None


def sanitize_unknown_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Rede de segurança: troca por np.nan qualquer valor categórico que não
    exista nas categorias vistas no treino (o imputador do pipeline sabe
    tratar NaN). Loga as categorias novas encontradas — informação útil de
    monitoramento, pois categorias inéditas já são um indício de drift."""
    global _categories_map
    if _categories_map is None:
        _categories_map = _known_categories(get_model())
        print(
            f"[monitoring-api] Colunas categóricas mapeadas: {len(_categories_map)}"
        )

    novas: Dict[str, list] = {}
    for col, cats in _categories_map.items():
        if col not in df.columns:
            continue
        mask = df[col].notna() & ~df[col].isin(cats)
        if mask.any():
            novas[col] = sorted(df.loc[mask, col].astype(str).unique().tolist())
            df.loc[mask, col] = np.nan
    if novas:
        print(f"[monitoring-api] Categorias NÃO vistas no treino -> NaN: {novas}")
    return df


def get_model():
    """Carrega o modelo pickle uma única vez (cache em memória)."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Modelo não encontrado em {MODEL_PATH}",
            )
        _model = joblib.load(MODEL_PATH)
        _patch_unknown_categories(_model)
    return _model


def prepare_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Converte a lista de registros em DataFrame, trocando nulos por np.nan."""
    df = pd.DataFrame(records)
    # None / NaN de JSON viram np.nan, exigência do modelo
    df = df.where(pd.notnull(df), np.nan)
    return df


def score_dataframe(df: pd.DataFrame) -> np.ndarray:
    """Escora um DataFrame: probabilidade da classe 1 (coluna 'score')."""
    model = get_model()
    features = df.drop(columns=["TARGET", "REF_DATE"], errors="ignore")
    features = sanitize_unknown_categories(features)
    proba = model.predict_proba(features)[:, 1]
    return proba


def get_test_scores() -> np.ndarray:
    """Escora a base de Teste uma única vez e mantém em cache (referência do KS)."""
    global _test_scores
    if _test_scores is None:
        if not TEST_BASE_PATH.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Base de Teste não encontrada em {TEST_BASE_PATH}",
            )
        test_df = pd.read_csv(TEST_BASE_PATH, compression="gzip")
        test_df = test_df.where(pd.notnull(test_df), np.nan)
        _test_scores = score_dataframe(test_df)
    return _test_scores


# ---------------------------------------------------------------------------
# Schemas (Pydantic)
# ---------------------------------------------------------------------------
class PerformanceRequest(BaseModel):
    """Lote de registros. Cada registro é um dicionário livre contendo as
    variáveis do modelo + REF_DATE + TARGET."""
    records: List[Dict[str, Any]] = Field(
        ...,
        description="Lista de registros com variáveis do modelo, REF_DATE e TARGET",
    )


class PerformanceResponse(BaseModel):
    volumetria: Dict[str, int] = Field(
        ..., description="Quantidade de registros por mês (AAAA-MM)"
    )
    auc_roc: float = Field(..., description="Área sob a curva ROC no lote enviado")
    n_registros: int


class AdherenceRequest(BaseModel):
    dataset_path: str = Field(
        ...,
        description="Caminho local para o dataset (.gz) a ser comparado com a base de Teste",
        examples=["../datasets/credit_01/train.gz"],
    )


class AdherenceResponse(BaseModel):
    dataset_path: str
    ks_statistic: float = Field(..., description="Estatística do teste de Kolmogorov-Smirnov")
    ks_p_value: float = Field(..., description="p-valor do teste KS")
    n_registros_input: int
    n_registros_teste: int
    interpretacao: str


# ---------------------------------------------------------------------------
# Endpoint 1.1 — Performance e volumetria
# ---------------------------------------------------------------------------
@app.post("/performance", response_model=PerformanceResponse, tags=["Monitoramento"])
def performance(payload: PerformanceRequest):
    """
    Recebe uma lista de registros (com REF_DATE e TARGET) e retorna:

    - **volumetria**: contagem de registros por mês (baseada em REF_DATE)
    - **auc_roc**: performance do modelo pré-treinado no lote (área sob a curva ROC)
    """
    if not payload.records:
        raise HTTPException(status_code=422, detail="A lista de registros está vazia.")

    df = prepare_dataframe(payload.records)

    if "REF_DATE" not in df.columns:
        raise HTTPException(status_code=422, detail="Registros sem a coluna REF_DATE.")
    if "TARGET" not in df.columns:
        raise HTTPException(status_code=422, detail="Registros sem a coluna TARGET.")

    # (a) Volumetria por mês
    ref_dates = pd.to_datetime(df["REF_DATE"], utc=True, errors="coerce")
    if ref_dates.isna().any():
        raise HTTPException(status_code=422, detail="Há valores de REF_DATE inválidos.")
    volumetria = (
        ref_dates.dt.strftime("%Y-%m").value_counts().sort_index().to_dict()
    )

    # (b) Performance: AUC-ROC
    y_true = df["TARGET"].astype(int)
    if y_true.nunique() < 2:
        raise HTTPException(
            status_code=422,
            detail="AUC-ROC indefinida: o lote contém apenas uma classe de TARGET.",
        )
    scores = score_dataframe(df)
    auc = roc_auc_score(y_true, scores)

    return PerformanceResponse(
        volumetria=volumetria,
        auc_roc=round(float(auc), 6),
        n_registros=len(df),
    )


# ---------------------------------------------------------------------------
# Endpoint 1.2 — Aderência
# ---------------------------------------------------------------------------
@app.post("/aderencia", response_model=AdherenceResponse, tags=["Monitoramento"])
def aderencia(payload: AdherenceRequest):
    """
    Recebe o caminho local de um dataset, escora a base com o modelo pré-treinado
    e calcula a distância entre a distribuição de scores dessa base e a da base
    de **Teste** da modelagem, usando o teste de **Kolmogorov-Smirnov**.
    """
    dataset_path = Path(payload.dataset_path)
    if not dataset_path.is_absolute():
        # caminhos relativos são resolvidos a partir da pasta monitoring/
        dataset_path = (BASE_DIR / dataset_path).resolve()

    if not dataset_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Dataset não encontrado: {dataset_path}"
        )

    try:
        input_df = pd.read_csv(dataset_path, compression="gzip")
    except Exception:
        # fallback: deixa o pandas inferir a compressão
        input_df = pd.read_csv(dataset_path, compression="infer")

    input_df = input_df.where(pd.notnull(input_df), np.nan)

    input_scores = score_dataframe(input_df)
    test_scores = get_test_scores()

    ks = ks_2samp(input_scores, test_scores)

    if ks.pvalue < 0.05:
        interpretacao = (
            "p-valor < 0.05: rejeita-se a hipótese de que as distribuições de score "
            "são iguais — há indício de deslocamento (drift) em relação à base de Teste."
        )
    else:
        interpretacao = (
            "p-valor >= 0.05: não há evidência estatística de diferença entre a "
            "distribuição de scores da base enviada e a da base de Teste."
        )

    return AdherenceResponse(
        dataset_path=str(dataset_path),
        ks_statistic=round(float(ks.statistic), 6),
        ks_p_value=float(ks.pvalue),
        n_registros_input=len(input_df),
        n_registros_teste=len(test_scores),
        interpretacao=interpretacao,
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", tags=["Infra"])
def health():
    return {"status": "ok"}
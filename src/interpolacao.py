"""F3 · Interpolação e comitê — ESQUELETO, a preencher pelo responsável da frente.

O que esta frente entrega (seções 2.3, 4.4 e 4.6)
  1. interpolar, curva, barreira: o caminho linear θ(α) = (1 − α)·θA + α·θB e a barreira.
  2. comite: média das probabilidades de saída de vários modelos (Bishop, eq. 9.42).
  3. avaliar_par: curvas e barreiras de UM par nos conjuntos de teste e de treino.
  4. calcular_condicao: todos os pares de C1, C2 ou C3, salvando
     curvas_<dataset>_<condicao>.csv e barreiras_<dataset>_<condicao>.csv.
  5. calcular_comite: comitê de cada par de C1, salvando comite_<dataset>.csv.

A F4 usa avaliar_par e calcular_condicao (para C3 e para a largura), então mantenham
as assinaturas. Para começar sem checkpoints, usem modelos aleatórios
(modelos.criar_mlp): os testes e a 1ª seção do notebook 02 fazem isso.

Contrato verificado por tests/test_interpolacao.py:  pytest tests/test_interpolacao.py -rs
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np  # noqa: F401
import pandas as pd
import torch

from src import config
from src.dados import conjuntos_avaliacao  # noqa: F401
from src.modelos import avaliar_pesos, modelo_de_pesos  # noqa: F401
from src.utils import carregar_checkpoint, salvar_tabela  # noqa: F401


def interpolar(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    """Pesos do ponto α do caminho linear: (1 − α)·sd_a + α·sd_b, chave a chave.

    α = 0 devolve uma cópia de sd_a, α = 1 uma cópia de sd_b e α = 0,5 é o modelo médio.
    Não pode alterar sd_a nem sd_b: crie tensores novos.
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar interpolar")


def curva(sd_a: dict, sd_b: dict, X: torch.Tensor, y: torch.Tensor,
          alphas: Sequence[float] = config.ALPHAS) -> pd.DataFrame:
    """Perda e acurácia ao longo do caminho linear entre sd_a e sd_b, avaliadas em (X, y).

    Devolve um DataFrame com uma linha por α, na ordem de `alphas`, e as colunas
    "alpha", "perda" (entropia cruzada média) e "acuracia" (de 0 a 1).
    Dica: para cada α, avaliar_pesos(interpolar(sd_a, sd_b, α), X, y).
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar curva")


def barreira(alphas: Sequence[float], valores: Sequence[float]) -> float:
    """Barreira de um caminho (seção 2.3): maior excesso de `valores` sobre a reta entre os extremos.

        B = max_α [ v(α) − ((1 − α)·v(0) + α·v(1)) ]

    `alphas` em ordem crescente, de 0 a 1, e `valores` do mesmo tamanho (listas, arrays
    ou colunas de DataFrame). Serve para perdas (barreira de perda) e para erros em p.p.
    (barreira de erro, com v = 100·(1 − acurácia)). Como o excesso é zero nos extremos,
    a barreira nunca é negativa.
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar barreira")


def comite(sds: Sequence[dict], X: torch.Tensor, y: torch.Tensor) -> dict:
    """Comitê: média das probabilidades (softmax) dos modelos, avaliada em (X, y).

    Devolve {"perda": ..., "acuracia": ...}, com perda = média de −log p̄(y | x), em que
    p̄ é a média das probabilidades dos modelos, e acurácia pelo argmax de p̄.
    Dica numérica: log p̄ = logsumexp_m(log_softmax_m) − log M (torch.logsumexp).
    Com modelos idênticos, o resultado tem que ser igual ao de um modelo sozinho.
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar comite")


def avaliar_par(sd_a: dict, sd_b: dict, conjuntos: dict[str, tuple[torch.Tensor, torch.Tensor]],
                alphas: Sequence[float] = config.ALPHAS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curvas e barreiras de um par, em cada conjunto de avaliação.

    conjuntos: {"teste": (X, y), "treino": (X, y)}, como em dados.conjuntos_avaliacao(dados).

    Devolve (curvas, barreiras):
      curvas     colunas "conjunto", "alpha", "perda", "acuracia" (uma linha por conjunto e α)
      barreiras  uma linha por conjunto, com "conjunto", "barreira_perda", "barreira_erro_pp",
                 "perda_a", "perda_b", "perda_media", "acuracia_a", "acuracia_b", "acuracia_media"
                 (a = α 0, b = α 1, media = α config.ALPHA_MEDIO)
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar avaliar_par")


def calcular_condicao(condicao: str, dados: dict,
                      transformar_b: Callable[[dict, dict], dict] | None = None) -> pd.DataFrame:
    """Roda avaliar_par em todos os pares de uma condição e salva as tabelas.

    condicao       "C1", "C2" ou "C3".
    transformar_b  obrigatório para "C3": função (sd_a, sd_b) -> sd_b alinhado,
                   fornecida pela F4 (alinhamento.alinhar_b_em_a).

    Passos
      1. conjuntos = conjuntos_avaliacao(dados); dispositivo = dados["X_teste"].device
      2. Para par, (spec_a, spec_b) em enumerate(config.pares(condicao, dados["dataset"])):
           sd_a, _ = carregar_checkpoint(spec_a["id"], dispositivo)  (idem para B)
           se transformar_b: sd_b = transformar_b(sd_a, sd_b)
           curvas, barreiras = avaliar_par(sd_a, sd_b, conjuntos)
           acrescentar dataset, condicao, largura, par, id_a, id_b nas duas tabelas
      3. salvar_tabela(curvas, "curvas", dataset, condicao) e
         salvar_tabela(barreiras, "barreiras", dataset, condicao)
    Devolve a tabela de barreiras.
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar calcular_condicao")


def calcular_comite(dados: dict) -> pd.DataFrame:
    """Comitê de cada par de C1, no conjunto de teste, salvo em comite_<dataset>.csv.

    Colunas: config.COLUNAS["comite"]. A F5 junta esta tabela com as barreiras de C1 e de C3
    (coluna acuracia_media) para testar H4 e montar a Figura 2.
    """
    # TODO(F3)
    raise NotImplementedError("F3: implementar calcular_comite")

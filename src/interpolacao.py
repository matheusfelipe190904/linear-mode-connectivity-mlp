"""F3 · Interpolação e comitê.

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

import numpy as np
import pandas as pd
import torch

from src import config
from src.dados import conjuntos_avaliacao
from src.modelos import avaliar_pesos, modelo_de_pesos
from src.utils import carregar_checkpoint, salvar_tabela


def interpolar(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    """Pesos do ponto α do caminho linear: (1 − α)·sd_a + α·sd_b, chave a chave.

    α = 0 devolve uma cópia de sd_a, α = 1 uma cópia de sd_b e α = 0,5 é o modelo médio.
    Não pode alterar sd_a nem sd_b: crie tensores novos.
    """
    alpha = float(alpha)
    return {chave: (1 - alpha) * sd_a[chave] + alpha * sd_b[chave] for chave in sd_a}


def curva(sd_a: dict, sd_b: dict, X: torch.Tensor, y: torch.Tensor,
          alphas: Sequence[float] = config.ALPHAS) -> pd.DataFrame:
    """Perda e acurácia ao longo do caminho linear entre sd_a e sd_b, avaliadas em (X, y).

    Devolve um DataFrame com uma linha por α, na ordem de `alphas`, e as colunas
    "alpha", "perda" (entropia cruzada média) e "acuracia" (de 0 a 1).
    Dica: para cada α, avaliar_pesos(interpolar(sd_a, sd_b, α), X, y).
    """
    linhas = []
    for alpha in alphas:
        resultado = avaliar_pesos(interpolar(sd_a, sd_b, alpha), X, y)
        linhas.append({"alpha": float(alpha), **resultado})
    return pd.DataFrame(linhas, columns=["alpha", "perda", "acuracia"])


def barreira(alphas: Sequence[float], valores: Sequence[float]) -> float:
    """Barreira de um caminho (seção 2.3): maior excesso de `valores` sobre a reta entre os extremos.

        B = max_α [ v(α) − ((1 − α)·v(0) + α·v(1)) ]

    `alphas` em ordem crescente, de 0 a 1, e `valores` do mesmo tamanho (listas, arrays
    ou colunas de DataFrame). Serve para perdas (barreira de perda) e para erros em p.p.
    (barreira de erro, com v = 100·(1 − acurácia)). Como o excesso é zero nos extremos,
    a barreira nunca é negativa.
    """
    alphas = np.asarray(alphas, dtype=float)
    valores = np.asarray(valores, dtype=float)
    reta = (1 - alphas) * valores[0] + alphas * valores[-1]
    return float(max(0.0, np.max(valores - reta)))


def comite(sds: Sequence[dict], X: torch.Tensor, y: torch.Tensor) -> dict:
    """Comitê: média das probabilidades (softmax) dos modelos, avaliada em (X, y).

    Devolve {"perda": ..., "acuracia": ...}, com perda = média de −log p̄(y | x), em que
    p̄ é a média das probabilidades dos modelos, e acurácia pelo argmax de p̄.
    Dica numérica: log p̄ = logsumexp_m(log_softmax_m) − log M (torch.logsumexp).
    Com modelos idênticos, o resultado tem que ser igual ao de um modelo sozinho.
    """
    with torch.no_grad():
        log_probs = torch.stack([
            torch.log_softmax(modelo_de_pesos(sd, X.device).eval()(X), dim=1) for sd in sds
        ])                                                    # (M, N, classes)
        log_p_media = torch.logsumexp(log_probs, dim=0) - np.log(len(sds))
        perda = -log_p_media[torch.arange(len(y), device=y.device), y].mean().item()
        acuracia = (log_p_media.argmax(dim=1) == y).float().mean().item()
    return {"perda": perda, "acuracia": acuracia}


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
    todas_curvas, barreiras = [], []
    for nome, (X, y) in conjuntos.items():
        tabela = curva(sd_a, sd_b, X, y, alphas)
        todas_curvas.append(tabela.assign(conjunto=nome))
        por_alpha = tabela.set_index("alpha")
        barreiras.append({
            "conjunto": nome,
            "barreira_perda": barreira(tabela["alpha"], tabela["perda"]),
            "barreira_erro_pp": barreira(tabela["alpha"], 100 * (1 - tabela["acuracia"])),
            "perda_a": tabela["perda"].iloc[0],
            "perda_b": tabela["perda"].iloc[-1],
            "perda_media": por_alpha.loc[config.ALPHA_MEDIO, "perda"],
            "acuracia_a": tabela["acuracia"].iloc[0],
            "acuracia_b": tabela["acuracia"].iloc[-1],
            "acuracia_media": por_alpha.loc[config.ALPHA_MEDIO, "acuracia"],
        })
    curvas = pd.concat(todas_curvas, ignore_index=True)[["conjunto", "alpha", "perda", "acuracia"]]
    return curvas, pd.DataFrame(barreiras)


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
    if condicao not in ("C1", "C2", "C3"):
        raise ValueError(f"condição deve ser C1, C2 ou C3, não {condicao!r}")
    if condicao == "C3" and transformar_b is None:
        raise ValueError("C3 exige transformar_b (alinhamento.alinhar_b_em_a, da F4)")

    dataset = dados["dataset"]
    conjuntos = conjuntos_avaliacao(dados)
    dispositivo = dados["X_teste"].device
    todas_curvas, todas_barreiras = [], []
    for par, (spec_a, spec_b) in enumerate(config.pares(condicao, dataset)):
        sd_a, _ = carregar_checkpoint(spec_a["id"], dispositivo)
        sd_b, _ = carregar_checkpoint(spec_b["id"], dispositivo)
        if transformar_b is not None:
            sd_b = transformar_b(sd_a, sd_b)
        curvas, barreiras = avaliar_par(sd_a, sd_b, conjuntos)
        identificacao = {"dataset": dataset, "condicao": condicao, "largura": spec_a["largura"],
                         "par": par, "id_a": spec_a["id"], "id_b": spec_b["id"]}
        todas_curvas.append(curvas.assign(**identificacao))
        todas_barreiras.append(barreiras.assign(**identificacao))

    curvas = pd.concat(todas_curvas, ignore_index=True)
    barreiras = pd.concat(todas_barreiras, ignore_index=True)
    salvar_tabela(curvas, "curvas", dataset, condicao)
    salvar_tabela(barreiras, "barreiras", dataset, condicao)
    return barreiras[config.COLUNAS["barreiras"]]


def calcular_comite(dados: dict) -> pd.DataFrame:
    """Comitê de cada par de C1, no conjunto de teste, salvo em comite_<dataset>.csv.

    Colunas: config.COLUNAS["comite"]. A F5 junta esta tabela com as barreiras de C1 e de C3
    (coluna acuracia_media) para testar H4 e montar a Figura 2.
    """
    dataset = dados["dataset"]
    X, y = dados["X_teste"], dados["y_teste"]
    linhas = []
    for par, (spec_a, spec_b) in enumerate(config.pares("C1", dataset)):
        sd_a, _ = carregar_checkpoint(spec_a["id"], X.device)
        sd_b, _ = carregar_checkpoint(spec_b["id"], X.device)
        resultado = comite([sd_a, sd_b], X, y)
        linhas.append({"dataset": dataset, "largura": spec_a["largura"], "par": par,
                       "id_a": spec_a["id"], "id_b": spec_b["id"],
                       "perda_comite": resultado["perda"], "acuracia_comite": resultado["acuracia"]})
    tabela = pd.DataFrame(linhas, columns=config.COLUNAS["comite"])
    salvar_tabela(tabela, "comite", dataset)
    return tabela

"""Extra · Curva de Bézier (C4) — responsável: Matheus Felipe.

Pergunta (P6, hipótese H5): mesmo quando a reta entre dois modelos independentes (um par
de C1) tem barreira, existe um caminho CURVO de perda baixa entre eles? (Garipov et al., 2018)

A curva é uma Bézier quadrática no espaço de pesos:

    φ(t) = (1 − t)²·θA + 2t(1 − t)·θc + t²·θB,      t ∈ [0, 1]

Os extremos θA e θB são os dois modelos do par e ficam fixos. Só o ponto de controle θc é
treinado, para minimizar a perda média ao longo da curva: a cada minilote sorteia-se um t
uniforme em [0, 1] e dá-se um passo no gradiente da perda de φ(t) em relação a θc. θc começa
no ponto médio (θA + θB)/2, e com esse valor a curva coincide com a reta: o treino parte
do caminho linear e o entorta. Hiperparâmetros: os mesmos do treino dos modelos (config.TREINO).

O que este módulo entrega
  1. pesos_na_curva e treinar_curva: a curva e o treino de um ponto de controle.
  2. avaliar_curva: perda e acurácia em 21 pontos da curva e a barreira (seção 2.3).
  3. treinar_curvas e avaliar_curvas: os 10 pares de C1, com um checkpoint por ponto de
     controle (<dataset>-C4-pXX.pt) e as tabelas curvas_<dataset>_C4.csv e
     barreiras_<dataset>_C4.csv. Nelas, "alpha" é o parâmetro t da curva.

A barreira usa interpolacao.barreira (F3), para a C4 seguir exatamente a mesma definição das
outras condições. O treino das curvas não depende da F3; a avaliação, sim.

Contrato verificado por tests/test_curvas.py:  pytest tests/test_curvas.py -rs
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence

import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import functional_call

from src import config
from src.config import TREINO, ConfigTreino
from src.dados import conjuntos_avaliacao, iterar_lotes
from src.interpolacao import barreira
from src.modelos import avaliar_pesos, modelo_de_pesos
from src.treino import criar_otimizador
from src.utils import carregar_checkpoint, checkpoint_existe, configurar_determinismo, salvar_checkpoint, salvar_tabela


def pesos_na_curva(sd_a: dict, sd_controle: dict, sd_b: dict, t: float) -> dict:
    """Pesos do ponto t da curva: (1 − t)²·A + 2t(1 − t)·controle + t²·B, chave a chave."""
    return {chave: (1 - t) ** 2 * sd_a[chave] + 2 * t * (1 - t) * sd_controle[chave] + t ** 2 * sd_b[chave]
            for chave in sd_a}


def treinar_curva(sd_a: dict, sd_b: dict, dados: dict, semente_lotes: int, semente_t: int,
                  cfg: ConfigTreino = TREINO, dispositivo=None, verbose: bool = False) -> tuple[dict, dict]:
    """Treina o ponto de controle da curva entre sd_a e sd_b e devolve (sd_controle, historico).

    semente_lotes  ordem dos minilotes (como a semente_dados do treino dos modelos)
    semente_t      sorteio do t de cada minilote
    historico      "perda_treino" (perda média ao longo da curva, por época), "tempo_s" e, se
                   houver validação, "acuracia_val_meio" (acurácia de validação em t = 0,5, por época)
    Os extremos sd_a e sd_b não são alterados. O teste nunca é usado aqui.
    """
    configurar_determinismo()
    dispositivo = torch.device(dispositivo) if dispositivo is not None else dados["X_treino"].device
    X, y = dados["X_treino"].to(dispositivo), dados["y_treino"].to(dispositivo)
    tem_validacao = "X_val" in dados and "y_val" in dados
    if tem_validacao:
        X_val, y_val = dados["X_val"].to(dispositivo), dados["y_val"].to(dispositivo)

    A = {chave: tensor.detach().to(dispositivo) for chave, tensor in sd_a.items()}
    B = {chave: tensor.detach().to(dispositivo) for chave, tensor in sd_b.items()}
    # Ponto de controle no meio: a curva começa igual à reta.
    controle = {chave: ((A[chave] + B[chave]) / 2).clone().requires_grad_(True) for chave in A}
    arquitetura = modelo_de_pesos(sd_a, dispositivo)   # só a estrutura: os pesos vêm da curva
    otimizador = criar_otimizador(controle.values(), cfg)
    gerador_lotes = torch.Generator().manual_seed(semente_lotes)
    gerador_t = torch.Generator().manual_seed(semente_t)

    historico = {"perda_treino": []}
    if tem_validacao:
        historico["acuracia_val_meio"] = []

    inicio = time.perf_counter()
    for epoca in range(1, cfg.epocas + 1):
        soma_perdas = torch.zeros((), device=dispositivo)
        for xb, yb in iterar_lotes(X, y, cfg.tamanho_lote, gerador_lotes):
            t = torch.rand((), generator=gerador_t).item()
            logits = functional_call(arquitetura, pesos_na_curva(A, controle, B, t), (xb,))
            perda = F.cross_entropy(logits, yb)
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            otimizador.step()
            soma_perdas += perda.detach() * len(yb)
        historico["perda_treino"].append(soma_perdas.item() / len(X))

        linha = f"época {epoca:2d}/{cfg.epocas} | perda média na curva {historico['perda_treino'][-1]:.4f}"
        if tem_validacao:
            with torch.no_grad():
                meio = pesos_na_curva(A, controle, B, config.ALPHA_MEDIO)
            historico["acuracia_val_meio"].append(avaliar_pesos(meio, X_val, y_val)["acuracia"])
            linha += f" | acurácia de validação no meio da curva {historico['acuracia_val_meio'][-1]:.4f}"
        if verbose:
            print(linha)
    historico["tempo_s"] = time.perf_counter() - inicio

    sd_controle = {chave: tensor.detach().cpu() for chave, tensor in controle.items()}
    return sd_controle, historico


def avaliar_curva(sd_a: dict, sd_controle: dict, sd_b: dict,
                  conjuntos: dict[str, tuple[torch.Tensor, torch.Tensor]],
                  alphas: Sequence[float] = config.ALPHAS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curvas e barreiras ao longo da curva de Bézier, no mesmo formato de interpolacao.avaliar_par.

    Devolve (curvas, barreiras): curvas com "conjunto", "alpha" (= t), "perda" e "acuracia";
    barreiras com uma linha por conjunto ("media" = ponto t = 0,5 da curva).
    """
    curvas, barreiras = [], []
    for nome, (X, y) in conjuntos.items():
        linhas = []
        for t in alphas:
            resultado = avaliar_pesos(pesos_na_curva(sd_a, sd_controle, sd_b, t), X, y)
            linhas.append({"conjunto": nome, "alpha": float(t), **resultado})
        curva = pd.DataFrame(linhas)
        curvas.append(curva)
        por_t = curva.set_index("alpha")
        barreiras.append({
            "conjunto": nome,
            "barreira_perda": barreira(curva["alpha"], curva["perda"]),
            "barreira_erro_pp": barreira(curva["alpha"], 100 * (1 - curva["acuracia"])),
            "perda_a": curva["perda"].iloc[0],
            "perda_b": curva["perda"].iloc[-1],
            "perda_media": por_t.loc[config.ALPHA_MEDIO, "perda"],
            "acuracia_a": curva["acuracia"].iloc[0],
            "acuracia_b": curva["acuracia"].iloc[-1],
            "acuracia_media": por_t.loc[config.ALPHA_MEDIO, "acuracia"],
        })
    return pd.concat(curvas, ignore_index=True), pd.DataFrame(barreiras)


def id_curva(dataset: str, par: int) -> str:
    """Nome do checkpoint do ponto de controle de um par, ex.: "fashion_mnist-C4-p03"."""
    return f"{dataset}-C4-p{par:02d}"


def _conferir_curva(id_ponto: str, metadados: dict, esperado: dict, config_atual: dict) -> None:
    """Recusa um ponto de controle salvo com outros extremos, sementes ou config de treino."""
    divergencias = [campo for campo, valor in esperado.items() if metadados.get(campo) != valor]
    if metadados.get("config") != config_atual:
        divergencias.append("config de treino")
    if divergencias:
        raise ValueError(
            f"O checkpoint {id_ponto} não bate com o pré-registro ({', '.join(divergencias)}). "
            "Apague esse arquivo da pasta de checkpoints ou rode com sobrescrever=True."
        )


def treinar_curvas(dados: dict, cfg: ConfigTreino = TREINO, dispositivo=None,
                   sobrescrever: bool = False) -> pd.DataFrame:
    """Treina o ponto de controle de cada par de C1 e salva um checkpoint por par.

    É RETOMÁVEL, como treino.treinar_condicao: pula os pares cujo checkpoint já existe.
    Precisa dos checkpoints de C1 do mesmo dataset (F2). Devolve um resumo por par.
    """
    dispositivo = torch.device(dispositivo) if dispositivo is not None else dados["X_treino"].device
    dataset = dados["dataset"]
    pares = config.pares("C4", dataset)
    config_atual = dataclasses.asdict(cfg)

    linhas = []
    for par, (spec_a, spec_b) in enumerate(pares):
        id_ponto = id_curva(dataset, par)
        esperado = {"par": par, "id_a": spec_a["id"], "id_b": spec_b["id"],
                    "semente_lotes": config.SEMENTE_LOTES_C4 + par, "semente_t": config.SEMENTE_T_C4 + par}
        if checkpoint_existe(id_ponto) and not sobrescrever:
            _, metadados = carregar_checkpoint(id_ponto)
            _conferir_curva(id_ponto, metadados, esperado, config_atual)
            historico, origem = metadados["historico"], "do checkpoint"
        else:
            sd_a, _ = carregar_checkpoint(spec_a["id"], dispositivo)
            sd_b, _ = carregar_checkpoint(spec_b["id"], dispositivo)
            controle, historico = treinar_curva(sd_a, sd_b, dados, esperado["semente_lotes"],
                                                esperado["semente_t"], cfg, dispositivo)
            salvar_checkpoint(id_ponto, controle, {**esperado, "historico": historico, "config": config_atual})
            origem = "treinada agora"
        linhas.append({"par": par, "id_curva": id_ponto, "id_a": spec_a["id"], "id_b": spec_b["id"],
                       "perda_final_na_curva": historico["perda_treino"][-1], "tempo_s": historico["tempo_s"]})
        print(f"[{par + 1:2d}/{len(pares)}] {id_ponto}: perda média na curva "
              f"{historico['perda_treino'][-1]:.4f} | {historico['tempo_s']:5.1f} s ({origem})")
    return pd.DataFrame(linhas)


def avaliar_curvas(dados: dict) -> pd.DataFrame:
    """Avalia as curvas de todos os pares de C1 e salva curvas_ e barreiras_<dataset>_C4.csv.

    Precisa dos pontos de controle (treinar_curvas) e de interpolacao.barreira (F3).
    Devolve a tabela de barreiras.
    """
    dataset = dados["dataset"]
    dispositivo = dados["X_teste"].device
    conjuntos = conjuntos_avaliacao(dados)
    todas_curvas, todas_barreiras = [], []
    for par, (spec_a, spec_b) in enumerate(config.pares("C4", dataset)):
        sd_a, _ = carregar_checkpoint(spec_a["id"], dispositivo)
        sd_b, _ = carregar_checkpoint(spec_b["id"], dispositivo)
        controle, _ = carregar_checkpoint(id_curva(dataset, par), dispositivo)
        curvas, barreiras = avaliar_curva(sd_a, controle, sd_b, conjuntos)
        identificacao = {"dataset": dataset, "condicao": "C4", "largura": spec_a["largura"], "par": par,
                         "id_a": spec_a["id"], "id_b": spec_b["id"]}
        todas_curvas.append(curvas.assign(**identificacao))
        todas_barreiras.append(barreiras.assign(**identificacao))
    curvas = pd.concat(todas_curvas, ignore_index=True)
    barreiras = pd.concat(todas_barreiras, ignore_index=True)
    salvar_tabela(curvas, "curvas", dataset, "C4")
    salvar_tabela(barreiras, "barreiras", dataset, "C4")
    return barreiras

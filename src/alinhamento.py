"""F4 · Alinhamento por permutação.

Ideia (seção 4.5): reordenar os neurônios ocultos do modelo B, junto com os pesos que
entram e saem deles, não muda a função de B (Bishop, seção 6.2.4). O weight matching
(Ainsworth, Hayase e Srinivasa, 2023) escolhe a ordem que deixa B o mais parecido
possível com A, e só então os dois são interpolados (condição C3).

Convenção de permutação (usada em todo o projeto)
  - O MLP tem camadas lineares j = 0, 1, 2, 3; W_j tem forma (saídas, entradas).
  - Há uma permutação por camada oculta: perms = [p0, p1, p2], cada uma um LongTensor
    com uma permutação de 0..largura−1.
  - p_j[i] = qual neurônio de B vai para a posição i. Aplicada a B:
        W'_j = W_j[p_j][:, p_{j−1}]        b'_j = b_j[p_j]
    com p_{−1} = identidade (entrada, 784 pixels) e p_3 = identidade (saída, 10 classes).
    Ou seja: a camada j troca as LINHAS por p_j e as COLUNAS por p_{j−1}.

O que esta frente entrega
  1. aplicar_permutacao e verificar_equivalencia (controle de validade, seção 4.8).
  2. weight_matching.
  3. alinhar_b_em_a: a função `transformar_b` que a F3 usa para a C3.
  4. calcular_largura: barreiras antes e depois do alinhamento para cada largura (P5).
  5. (opcional) activation_matching, alternativa mais simples se faltar tempo.

Contrato verificado por tests/test_alinhamento.py:  pytest tests/test_alinhamento.py -rs
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from src import config
from src.dados import conjuntos_avaliacao
from src.interpolacao import avaliar_par
from src.modelos import camadas_de, modelo_de_pesos, state_dict_de
from src.utils import carregar_checkpoint, salvar_tabela


def aplicar_permutacao(sd: dict, perms: list[torch.Tensor]) -> dict:
    """Novo state_dict com os neurônios ocultos de `sd` reordenados por `perms`.

    Segue a convenção do topo do arquivo. Não altere `sd`.
    Dica: camadas_de(sd) dá [(W0, b0), ..., (W3, b3)] e state_dict_de(...) remonta o
    dicionário. Mova as permutações para o dispositivo dos pesos (p.to(W.device)).
    """
    camadas = camadas_de(sd)
    n = len(camadas)
    if len(perms) != n - 1:
        raise ValueError(f"esperava {n - 1} permutações (uma por camada oculta), recebi {len(perms)}")
    novas = []
    for j, (W, b) in enumerate(camadas):
        linhas = perms[j].to(W.device) if j < n - 1 else None       # p_j (a saída não se permuta)
        colunas = perms[j - 1].to(W.device) if j > 0 else None      # p_{j-1} (a entrada não se permuta)
        W_novo, b_novo = W, b
        if linhas is not None:
            W_novo, b_novo = W_novo[linhas], b_novo[linhas]
        if colunas is not None:
            W_novo = W_novo[:, colunas]
        novas.append((W_novo.clone(), b_novo.clone()))  # clone: o resultado nunca compartilha memória com sd
    return state_dict_de(novas)

def verificar_equivalencia(sd: dict, sd_permutado: dict, n_amostras: int = 1024, semente: int = 0) -> float:
    """Maior diferença absoluta entre os logits dos dois modelos em entradas aleatórias.

    Calcule em float64: em float32, a ordem diferente das somas já gera diferenças da
    ordem de 1e-6 mesmo com a permutação certa. Em float64, uma permutação correta dá
    diferença abaixo de 1e-10.
    Dica: modelo_de_pesos(sd, "cpu").double(); entradas
    torch.randn(n_amostras, 784, dtype=torch.float64, generator=torch.Generator().manual_seed(semente)).
    """
    X = torch.randn(n_amostras, config.ENTRADA, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(semente))
    with torch.no_grad():
        saida = modelo_de_pesos(sd, "cpu").double()(X)
        saida_permutada = modelo_de_pesos(sd_permutado, "cpu").double()(X)
    return (saida - saida_permutada).abs().max().item()

def weight_matching(sd_a: dict, sd_b: dict, max_iter: int = 100, semente: int = 0) -> list[torch.Tensor]:
    """Permutações que deixam B o mais parecido possível com A (Ainsworth et al., 2023).

    Objetivo: maximizar a soma, em todas as camadas, de ⟨W_j^A, W'_j^B⟩ + ⟨b_j^A, b'_j^B⟩
    (produto interno de Frobenius entre A e B permutado, com W'_j = W_j[p_j][:, p_{j−1}]).

    Descida coordenada
      1. Comece com todas as permutações iguais à identidade.
      2. Repita até max_iter vezes:
           para cada camada oculta j, numa ordem aleatória (np.random.default_rng(semente)):
             monte a matriz de semelhança S (largura x largura), com as outras permutações fixas:
               S = W_j^A @ W_j^B[:, p_{j−1}].T            pesos que ENTRAM nos neurônios da camada j
                 + W_{j+1}^A.T @ W_{j+1}^B[p_{j+1}, :]     pesos que SAEM deles
                 + outer(b_j^A, b_j^B)                      vieses
             resolva a atribuição:  _, p_novo = linear_sum_assignment(S, maximize=True)
             compare S[i, p_j[i]] somado (antigo) com S[i, p_novo[i]] somado (novo); guarde p_novo
           se nenhuma camada melhorou na rodada inteira, pare.
      3. Devolva [p0, p1, p2] como LongTensors (dtype torch.int64), na CPU.
    Faça as contas em float64 na CPU (.cpu().double()). Lembrete: p_{−1} e p_3 são identidades.
    """
    camadas_a = [(W.detach().cpu().double(), b.detach().cpu().double()) for W, b in camadas_de(sd_a)]
    camadas_b = [(W.detach().cpu().double(), b.detach().cpu().double()) for W, b in camadas_de(sd_b)]
    n_ocultas = len(camadas_a) - 1
    larguras = [camadas_a[j][0].shape[0] for j in range(n_ocultas)]
    perms = [torch.arange(largura) for largura in larguras]
    rng = np.random.default_rng(semente)

    for _ in range(max_iter):
        melhorou = False
        for j in rng.permutation(n_ocultas):
            j = int(j)
            WA, bA = camadas_a[j]
            WB, bB = camadas_b[j]
            # Pesos que ENTRAM nos neurônios da camada j (colunas de B já na ordem p_{j-1}).
            WB_entrada = WB if j == 0 else WB[:, perms[j - 1]]
            S = WA @ WB_entrada.T
            # Pesos que SAEM deles (linhas da camada j+1 de B na ordem p_{j+1}; a saída é identidade).
            WA_saida = camadas_a[j + 1][0]
            WB_saida = camadas_b[j + 1][0]
            if j + 1 < n_ocultas:
                WB_saida = WB_saida[perms[j + 1]]
            S = S + WA_saida.T @ WB_saida
            S = S + torch.outer(bA, bB)

            S_np = S.numpy()
            _, p_novo = linear_sum_assignment(S_np, maximize=True)
            linhas = np.arange(larguras[j])
            antigo = S_np[linhas, perms[j].numpy()].sum()
            novo = S_np[linhas, p_novo].sum()
            if novo > antigo + 1e-12 * max(1.0, abs(antigo)):
                melhorou = True
            perms[j] = torch.as_tensor(p_novo, dtype=torch.int64)
        if not melhorou:
            break
    return [p.to(torch.int64).cpu() for p in perms]

def alinhar_b_em_a(sd_a: dict, sd_b: dict, verificar: bool = True, tolerancia: float = 1e-8) -> dict:
    """weight_matching + aplicar_permutacao: é a `transformar_b` da condição C3 (F3).

    Se verificar=True, confere com verificar_equivalencia que o B permutado calcula a
    mesma função que o B original e lança AssertionError se a diferença passar de
    `tolerancia`. O resultado fica no mesmo dispositivo de sd_b.
    """
    perms = weight_matching(sd_a, sd_b)
    sd_alinhado = aplicar_permutacao(sd_b, perms)
    if verificar:
        diferenca = verificar_equivalencia(sd_b, sd_alinhado)
        if diferenca > tolerancia:
            raise AssertionError(
                f"O B permutado não calcula a mesma função que o B original "
                f"(diferença máxima {diferenca:.2e} > {tolerancia:.0e}). Erro na permutação."
            )
    return sd_alinhado

def calcular_largura(dados: dict) -> pd.DataFrame:
    """Varredura de largura (P5): barreiras antes e depois do alinhamento.

    Para cada largura em config.LARGURAS_P5 e cada par em config.pares("P5", dataset, largura):
      sem alinhamento: avaliar_par(sd_a, sd_b, conjuntos)                  -> condicao "P5-C1"
      com alinhamento: avaliar_par(sd_a, alinhar_b_em_a(sd_a, sd_b), ...)  -> condicao "P5-C3"
    Acrescente dataset, condicao, largura, par, id_a, id_b e salve com
    salvar_tabela(curvas, "curvas", dataset, "P5") e salvar_tabela(barreiras, "barreiras", dataset, "P5").
    Devolve a tabela de barreiras.
    """
    dataset = dados["dataset"]
    conjuntos = conjuntos_avaliacao(dados)
    dispositivo = dados["X_teste"].device
    todas_curvas, todas_barreiras = [], []
    for largura in config.LARGURAS_P5:
        for par, (spec_a, spec_b) in enumerate(config.pares("P5", dataset, largura)):
            sd_a, _ = carregar_checkpoint(spec_a["id"], dispositivo)
            sd_b, _ = carregar_checkpoint(spec_b["id"], dispositivo)
            variantes = {"P5-C1": sd_b, "P5-C3": alinhar_b_em_a(sd_a, sd_b)}
            for condicao, sd_b_usado in variantes.items():
                curvas, barreiras = avaliar_par(sd_a, sd_b_usado, conjuntos)
                identificacao = {"dataset": dataset, "condicao": condicao, "largura": largura,
                                 "par": par, "id_a": spec_a["id"], "id_b": spec_b["id"]}
                todas_curvas.append(curvas.assign(**identificacao))
                todas_barreiras.append(barreiras.assign(**identificacao))

    curvas = pd.concat(todas_curvas, ignore_index=True)
    barreiras = pd.concat(todas_barreiras, ignore_index=True)
    salvar_tabela(curvas, "curvas", dataset, "P5")
    salvar_tabela(barreiras, "barreiras", dataset, "P5")
    return barreiras[config.COLUNAS["barreiras"]]

def activation_matching(sd_a: dict, sd_b: dict, X: torch.Tensor) -> list[torch.Tensor]:
    """(Opcional) Alternativa ao weight matching, pela correlação das ativações.

    Para cada camada oculta j: calcule as ativações (após a ReLU) de A e de B em X
    (ex.: 5 mil imagens de treino), a matriz de correlação C[i, k] entre o neurônio i
    de A e o neurônio k de B, e resolva linear_sum_assignment(C, maximize=True).
    Cada camada é resolvida de forma independente. Mesma convenção de saída do
    weight_matching.
    """
    def ativacoes(sd: dict) -> list[torch.Tensor]:
        modelo = modelo_de_pesos(sd, X.device).eval()
        saidas, h = [], X
        with torch.no_grad():
            for camada in modelo.camadas[:-1]:
                h = torch.relu(camada(h))
                saidas.append(h.detach().cpu().double())
        return saidas

    perms = []
    for HA, HB in zip(ativacoes(sd_a), ativacoes(sd_b)):
        # Correlação de Pearson entre cada neurônio de A (linhas) e cada neurônio de B (colunas).
        ZA = (HA - HA.mean(0)) / (HA.std(0) + 1e-8)
        ZB = (HB - HB.mean(0)) / (HB.std(0) + 1e-8)
        C = (ZA.T @ ZB) / len(HA)
        _, p = linear_sum_assignment(C.numpy(), maximize=True)
        perms.append(torch.as_tensor(p, dtype=torch.int64))
    return perms
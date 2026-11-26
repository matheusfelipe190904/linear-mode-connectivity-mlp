"""F4 · Alinhamento por permutação — ESQUELETO, a preencher pelo responsável da frente.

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

import numpy as np  # noqa: F401
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment  # noqa: F401

from src import config  # noqa: F401
from src.dados import conjuntos_avaliacao  # noqa: F401
from src.interpolacao import avaliar_par  # noqa: F401
from src.modelos import camadas_de, modelo_de_pesos, state_dict_de  # noqa: F401
from src.utils import carregar_checkpoint, salvar_tabela  # noqa: F401


def aplicar_permutacao(sd: dict, perms: list[torch.Tensor]) -> dict:
    """Novo state_dict com os neurônios ocultos de `sd` reordenados por `perms`.

    Segue a convenção do topo do arquivo. Não altere `sd`.
    Dica: camadas_de(sd) dá [(W0, b0), ..., (W3, b3)] e state_dict_de(...) remonta o
    dicionário. Mova as permutações para o dispositivo dos pesos (p.to(W.device)).
    """
    # TODO(F4)
    raise NotImplementedError("F4: implementar aplicar_permutacao")


def verificar_equivalencia(sd: dict, sd_permutado: dict, n_amostras: int = 1024, semente: int = 0) -> float:
    """Maior diferença absoluta entre os logits dos dois modelos em entradas aleatórias.

    Calcule em float64: em float32, a ordem diferente das somas já gera diferenças da
    ordem de 1e-6 mesmo com a permutação certa. Em float64, uma permutação correta dá
    diferença abaixo de 1e-10.
    Dica: modelo_de_pesos(sd, "cpu").double(); entradas
    torch.randn(n_amostras, 784, dtype=torch.float64, generator=torch.Generator().manual_seed(semente)).
    """
    # TODO(F4)
    raise NotImplementedError("F4: implementar verificar_equivalencia")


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
    # TODO(F4)
    raise NotImplementedError("F4: implementar weight_matching")


def alinhar_b_em_a(sd_a: dict, sd_b: dict, verificar: bool = True, tolerancia: float = 1e-8) -> dict:
    """weight_matching + aplicar_permutacao: é a `transformar_b` da condição C3 (F3).

    Se verificar=True, confere com verificar_equivalencia que o B permutado calcula a
    mesma função que o B original e lança AssertionError se a diferença passar de
    `tolerancia`. O resultado fica no mesmo dispositivo de sd_b.
    """
    # TODO(F4)
    raise NotImplementedError("F4: implementar alinhar_b_em_a")


def calcular_largura(dados: dict) -> pd.DataFrame:
    """Varredura de largura (P5): barreiras antes e depois do alinhamento.

    Para cada largura em config.LARGURAS_P5 e cada par em config.pares("P5", dataset, largura):
      sem alinhamento: avaliar_par(sd_a, sd_b, conjuntos)                  -> condicao "P5-C1"
      com alinhamento: avaliar_par(sd_a, alinhar_b_em_a(sd_a, sd_b), ...)  -> condicao "P5-C3"
    Acrescente dataset, condicao, largura, par, id_a, id_b e salve com
    salvar_tabela(curvas, "curvas", dataset, "P5") e salvar_tabela(barreiras, "barreiras", dataset, "P5").
    Devolve a tabela de barreiras.
    """
    # TODO(F4)
    raise NotImplementedError("F4: implementar calcular_largura")


def activation_matching(sd_a: dict, sd_b: dict, X: torch.Tensor) -> list[torch.Tensor]:
    """(Opcional) Alternativa ao weight matching, pela correlação das ativações.

    Para cada camada oculta j: calcule as ativações (após a ReLU) de A e de B em X
    (ex.: 5 mil imagens de treino), a matriz de correlação C[i, k] entre o neurônio i
    de A e o neurônio k de B, e resolva linear_sum_assignment(C, maximize=True).
    Cada camada é resolvida de forma independente. Mesma convenção de saída do
    weight_matching.
    """
    # TODO(F4, opcional)
    raise NotImplementedError("F4 (opcional): implementar activation_matching")

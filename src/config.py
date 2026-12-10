"""Desenho experimental pré-registrado (seções 2 e 4 da proposta).

Módulo COMUM a todas as frentes, já pronto. Concentra tudo o que define o
experimento: hiperparâmetros, sementes, pares de modelos, grade de alfas,
critérios de decisão e o formato das tabelas que as frentes trocam entre si.

Regra do grupo: mudar um valor daqui muda o pré-registro. Combinem antes no
grupo e expliquem o motivo na descrição do PR.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Pastas
# ---------------------------------------------------------------------------
# As pastas são lidas na hora da chamada, e não na importação, para que a
# célula de configuração dos notebooks possa apontá-las para o Drive do grupo
# por variáveis de ambiente (MDP_DIR_CHECKPOINTS e MDP_DIR_RESULTADOS).

RAIZ_REPO = Path(__file__).resolve().parent.parent


def _pasta(variavel_ambiente: str, padrao: Path) -> Path:
    pasta = Path(os.environ.get(variavel_ambiente, str(padrao)))
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def dir_dados() -> Path:
    """Onde o torchvision guarda os dados baixados (fora do Git)."""
    return _pasta("MDP_DIR_DADOS", RAIZ_REPO / "data")


def dir_checkpoints() -> Path:
    """Checkpoints dos modelos. No Colab, a pasta compartilhada do Drive."""
    return _pasta("MDP_DIR_CHECKPOINTS", RAIZ_REPO / "checkpoints")


def dir_resultados() -> Path:
    """Tabelas e figuras. No Colab, a pasta compartilhada do Drive.

    No fim do trabalho, a F5 copia as versões finais para resultados/ no repositório.
    """
    return _pasta("MDP_DIR_RESULTADOS", RAIZ_REPO / "resultados")


def dir_tabelas() -> Path:
    pasta = dir_resultados() / "tabelas"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def dir_figuras() -> Path:
    pasta = dir_resultados() / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


# ---------------------------------------------------------------------------
# Dados (seção 4.1)
# ---------------------------------------------------------------------------
DATASET_PRINCIPAL = "fashion_mnist"
DATASET_VERIFICACAO = "mnist"
DATASETS = (DATASET_PRINCIPAL, DATASET_VERIFICACAO)

N_VALIDACAO = 5_000          # separadas do treino; usadas só no piloto
SEMENTE_DIVISAO = 0
N_TREINO_AVALIACAO = 10_000  # amostra fixa do treino para medir perda e barreira no treino
SEMENTE_SUBCONJUNTO = 1

# ---------------------------------------------------------------------------
# Modelo e treino (seção 4.2)
# ---------------------------------------------------------------------------
ENTRADA = 28 * 28
N_CLASSES = 10
N_CAMADAS_OCULTAS = 3
LARGURA_PADRAO = 512
LARGURAS_P5 = (64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class ConfigTreino:
    """Hiperparâmetros de treino, iguais em todas as condições."""

    otimizador: str = "adam"        # decisão em aberto 4: "adam" ou "sgd"
    taxa_aprendizado: float = 1e-3
    momento: float = 0.9            # só usado se otimizador == "sgd"
    tamanho_lote: int = 128
    epocas: int = 20                # sem parada antecipada
    decaimento_pesos: float = 0.0   # sem regularização L2


TREINO = ConfigTreino()

# ---------------------------------------------------------------------------
# Condições e sementes (seção 4.3)
# ---------------------------------------------------------------------------
# Cada modelo tem duas sementes independentes:
#   semente_init  -> pesos iniciais (usada só ao criar o MLP)
#   semente_dados -> ordem dos minilotes (gerador próprio do treino)
# As faixas não se sobrepõem, para nenhuma semente ser reaproveitada por acidente.
N_MODELOS_C1 = 20            # 10 pares disjuntos
N_MODELOS_C2 = 20            # 10 pares disjuntos
MODELOS_POR_LARGURA_P5 = 6   # 3 pares disjuntos por largura

SEMENTE_INIT_C1 = 1_000      # modelo i: 1000 + i
SEMENTE_DADOS_C1 = 2_000     # modelo i: 2000 + i
SEMENTE_INIT_C2 = 3_000      # a MESMA para todos os modelos de C2
SEMENTE_DADOS_C2 = 4_000     # modelo i: 4000 + i
SEMENTE_INIT_P5 = 5_000      # largura de índice k, modelo i: 5000 + 100k + i
SEMENTE_DADOS_P5 = 6_000     # largura de índice k, modelo i: 6000 + 100k + i

# Curva de Bézier (C4, emenda de 01/12): um ponto de controle por par de C1.
SEMENTE_LOTES_C4 = 7_000     # par k: 7000 + k (ordem dos minilotes no treino da curva)
SEMENTE_T_C4 = 8_000         # par k: 8000 + k (sorteio de t a cada minilote)

CONDICOES_TREINADAS = ("C1", "C2", "P5")
CONDICOES_PRINCIPAIS = ("C1", "C2", "C3", "C4")   # C3 e C4 reaproveitam os modelos de C1
CONDICOES_P5 = ("P5-C1", "P5-C3")                # largura: sem e com alinhamento


def especificacoes(condicao: str, dataset: str = DATASET_PRINCIPAL) -> list[dict]:
    """Modelos de uma condição, na ordem de treino.

    Cada item tem: id, dataset, condicao, indice, largura, semente_init e
    semente_dados. O id também é o nome do checkpoint (id + ".pt").

    "C1" e "C2" têm 20 modelos de largura 512. "P5" tem 6 modelos para cada
    largura de LARGURAS_P5, exceto 512, que reaproveita os modelos de C1.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset deve ser um de {DATASETS}, não {dataset!r}")
    if condicao == "C1":
        return [_spec(dataset, "C1", i, LARGURA_PADRAO, SEMENTE_INIT_C1 + i, SEMENTE_DADOS_C1 + i)
                for i in range(N_MODELOS_C1)]
    if condicao == "C2":
        return [_spec(dataset, "C2", i, LARGURA_PADRAO, SEMENTE_INIT_C2, SEMENTE_DADOS_C2 + i)
                for i in range(N_MODELOS_C2)]
    if condicao == "P5":
        return [_spec(dataset, "P5", i, largura, SEMENTE_INIT_P5 + 100 * k + i, SEMENTE_DADOS_P5 + 100 * k + i)
                for k, largura in enumerate(LARGURAS_P5) if largura != LARGURA_PADRAO
                for i in range(MODELOS_POR_LARGURA_P5)]
    raise ValueError(f"condição de treino deve ser uma de {CONDICOES_TREINADAS}, não {condicao!r}")


def _spec(dataset: str, condicao: str, indice: int, largura: int, semente_init: int, semente_dados: int) -> dict:
    if condicao == "P5":
        id_modelo = f"{dataset}-P5-w{largura:04d}-m{indice:02d}"
    else:
        id_modelo = f"{dataset}-{condicao}-m{indice:02d}"
    return {
        "id": id_modelo,
        "dataset": dataset,
        "condicao": condicao,
        "indice": indice,
        "largura": largura,
        "semente_init": semente_init,
        "semente_dados": semente_dados,
    }


def pares(condicao: str, dataset: str = DATASET_PRINCIPAL, largura: int | None = None) -> list[tuple[dict, dict]]:
    """Pares disjuntos de modelos comparados em cada condição.

    "C1", "C2": modelos (0, 1), (2, 3), ..., (18, 19) da própria condição.
    "C3": os mesmos pares de C1 (o alinhamento é aplicado depois, pela F4).
    "C4": os mesmos pares de C1 (a curva de Bézier liga A e B; src/curvas.py).
    "P5": exige `largura`; 3 pares por largura. Para 512, usa os 3 primeiros
          pares de C1, para todas as larguras terem o mesmo número de pares.

    Devolve pares de especificações (itens de `especificacoes`); o índice do
    par na lista é a coluna "par" das tabelas.
    """
    if condicao in ("C1", "C3", "C4"):
        modelos = especificacoes("C1", dataset)
    elif condicao == "C2":
        modelos = especificacoes("C2", dataset)
    elif condicao == "P5":
        if largura not in LARGURAS_P5:
            raise ValueError(f"P5 exige uma largura de {LARGURAS_P5}, não {largura!r}")
        if largura == LARGURA_PADRAO:
            modelos = especificacoes("C1", dataset)[:MODELOS_POR_LARGURA_P5]
        else:
            modelos = [s for s in especificacoes("P5", dataset) if s["largura"] == largura]
    else:
        raise ValueError(f"condição deve ser C1, C2, C3, C4 ou P5, não {condicao!r}")
    return [(modelos[i], modelos[i + 1]) for i in range(0, len(modelos), 2)]


# ---------------------------------------------------------------------------
# Interpolação e avaliação (seções 2.3, 4.4 e 4.7)
# ---------------------------------------------------------------------------
ALPHAS = tuple(round(i / 20, 2) for i in range(21))   # 0.0, 0.05, ..., 1.0
ALPHA_MEDIO = 0.5                                     # o "modelo médio"
CONJUNTOS = ("teste", "treino")                       # "treino" = amostra de N_TREINO_AVALIACAO

N_REAMOSTRAS_BOOTSTRAP = 10_000
NIVEL_CONFIANCA = 0.95
SEMENTE_BOOTSTRAP = 2026
LIMIAR_CONECTADO_PP = 2.0   # barreira de erro abaixo disto = linearmente conectados (critério de Frankle et al., 2020)

# ---------------------------------------------------------------------------
# Formato das tabelas trocadas entre as frentes (contrato)
# ---------------------------------------------------------------------------
# Arquivos em dir_tabelas(), com nome <tipo>_<dataset>[_<condicao>].csv
# (utils.salvar_tabela valida as colunas). Unidades: perda = entropia cruzada
# média (nats); acurácia de 0 a 1; barreira_erro_pp em pontos percentuais;
# "a" = alfa 0, "b" = alfa 1, "media" = alfa 0,5. Na C4, "alpha" é o parâmetro t da
# curva de Bézier, e "media" é o ponto do meio da curva (não a média dos pesos).
COLUNAS = {
    # F2 -> modelos_<dataset>_<C1|C2|P5>.csv: uma linha por modelo
    "modelos": [
        "id", "dataset", "condicao", "indice", "largura", "semente_init", "semente_dados",
        "perda_teste", "acuracia_teste", "perda_treino", "acuracia_treino", "tempo_s",
    ],
    # F3 (C1, C2), F4 (C3, P5) e curvas.py (C4) -> curvas_<dataset>_<condicao>.csv: par x conjunto x alfa
    "curvas": [
        "dataset", "condicao", "largura", "par", "id_a", "id_b", "conjunto", "alpha", "perda", "acuracia",
    ],
    # F3 (C1, C2), F4 (C3, P5) e curvas.py (C4) -> barreiras_<dataset>_<condicao>.csv: par x conjunto
    "barreiras": [
        "dataset", "condicao", "largura", "par", "id_a", "id_b", "conjunto",
        "barreira_perda", "barreira_erro_pp", "perda_a", "perda_b", "perda_media",
        "acuracia_a", "acuracia_b", "acuracia_media",
    ],
    # F3 -> comite_<dataset>.csv: uma linha por par de C1, no conjunto de teste
    "comite": [
        "dataset", "largura", "par", "id_a", "id_b", "perda_comite", "acuracia_comite",
    ],
}

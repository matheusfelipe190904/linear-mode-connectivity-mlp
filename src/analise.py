"""F5 · Análise e integração — responsável: Luccas José.

O que esta frente entrega (seções 4.7 e 5 da proposta)
  - intervalos de confiança por bootstrap;
  - Tabela 1 (sanidade), Tabela 2 (barreiras) e Tabela 3 (hipóteses H1 a H5);
  - Figura 1 (curvas em função de α), Figura 2 (acurácias por par) e Figura 3 (largura);
  - gerar_relatorio: tudo isso para um dataset, salvo em dir_tabelas() e dir_figuras().

Todas as decisões usam o conjunto de TESTE (conjunto == "teste"); as linhas de
"treino" entram só como apoio à interpretação.

Contrato verificado por tests/test_analise.py:  pytest tests/test_analise.py -rs
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.utils import ler_tabelas, salvar_figura

# Cores fixas por condição (a cor segue a condição em todas as figuras, nunca a ordem).
CORES = {
    "C1": "#257de0",       # azul: inicializações diferentes
    "C2": "#f47230",       # laranja: mesma inicialização
    "C3": "#00b894",       # verde-água: C1 alinhado
    "C4": "#f2a600",       # amarelo: curva de Bézier
    "comite": "#6a4ce2",   # violeta: comitê
    "extremos": "#9a9a9a", # cinza: modelos A e B (contexto)
}
CORES["P5-C1"], CORES["P5-C3"] = CORES["C1"], CORES["C3"]

NOMES = {
    "C1": "C1 · inicializações diferentes",
    "C2": "C2 · mesma inicialização",
    "C3": "C3 · C1 alinhado (weight matching)",
    "C4": "C4 · curva de Bézier (α = t)",
}

TIPOS_TABELA = ("modelos", "curvas", "barreiras", "comite")


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def carregar_resultados(dataset: str = config.DATASET_PRINCIPAL) -> dict[str, pd.DataFrame]:
    """Lê as tabelas de um dataset: {"modelos", "curvas", "barreiras", "comite"}.

    Usa ler_tabelas(tipo, dataset), que já junta todas as condições. Tabelas que ainda
    não existem (FileNotFoundError) ficam de fora do dicionário.
    """
    resultados = {}
    for tipo in TIPOS_TABELA:
        try:
            tabela = ler_tabelas(tipo, dataset)
        except FileNotFoundError:
            continue
        # O glob "tipo_<dataset>*" é exato para os nomes do projeto, mas filtrar pela
        # coluna evita misturar datasets se alguém salvar um arquivo com nome parecido.
        if "dataset" in tabela.columns:
            tabela = tabela[tabela["dataset"] == dataset].reset_index(drop=True)
        resultados[tipo] = tabela
    return resultados


def _teste(tabela: pd.DataFrame, condicao: str | None = None) -> pd.DataFrame:
    """Linhas do conjunto de teste (e de uma condição, se dada), ordenadas por par."""
    linhas = tabela[tabela["conjunto"] == "teste"] if "conjunto" in tabela.columns else tabela
    if condicao is not None:
        linhas = linhas[linhas["condicao"] == condicao]
    return linhas.sort_values("par").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bootstrap (seção 4.7)
# ---------------------------------------------------------------------------
def _limites(medias: np.ndarray, nivel: float) -> tuple[float, float]:
    inf, sup = np.quantile(medias, [(1 - nivel) / 2, (1 + nivel) / 2])
    return float(inf), float(sup)


def ic_bootstrap(valores: Sequence[float], n_reamostras: int = config.N_REAMOSTRAS_BOOTSTRAP,
                 nivel: float = config.NIVEL_CONFIANCA, semente: int = config.SEMENTE_BOOTSTRAP) -> dict:
    """Intervalo de confiança percentil da MÉDIA de `valores` (ex.: as 10 barreiras de uma condição).

    Devolve {"media": média observada, "inf": limite inferior, "sup": limite superior}.
    """
    valores = np.asarray(valores, dtype=float)
    if valores.ndim != 1 or len(valores) == 0:
        raise ValueError("ic_bootstrap espera uma sequência 1-D não vazia")
    rng = np.random.default_rng(semente)
    indices = rng.integers(0, len(valores), size=(n_reamostras, len(valores)))
    inf, sup = _limites(valores[indices].mean(axis=1), nivel)
    return {"media": float(valores.mean()), "inf": inf, "sup": sup}


def ic_diferenca_pareada(a: Sequence[float], b: Sequence[float], **kwargs) -> dict:
    """IC da média de (a − b) quando a[i] e b[i] vêm do MESMO par (C1 x C3; comitê x modelo médio).

    a e b precisam estar na mesma ordem de par.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"diferença pareada exige o mesmo número de pares ({a.shape} x {b.shape})")
    return ic_bootstrap(a - b, **kwargs)


def ic_diferenca_independente(a: Sequence[float], b: Sequence[float],
                              n_reamostras: int = config.N_REAMOSTRAS_BOOTSTRAP,
                              nivel: float = config.NIVEL_CONFIANCA,
                              semente: int = config.SEMENTE_BOOTSTRAP) -> dict:
    """IC de média(a) − média(b) quando os grupos são independentes (C1 x C2).

    a e b são reamostrados separadamente, cada um com o próprio tamanho.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("ic_diferenca_independente espera dois grupos não vazios")
    rng = np.random.default_rng(semente)
    medias_a = a[rng.integers(0, len(a), size=(n_reamostras, len(a)))].mean(axis=1)
    medias_b = b[rng.integers(0, len(b), size=(n_reamostras, len(b)))].mean(axis=1)
    inf, sup = _limites(medias_a - medias_b, nivel)
    return {"media": float(a.mean() - b.mean()), "inf": inf, "sup": sup}


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------
def tabela_modelos(modelos: pd.DataFrame) -> pd.DataFrame:
    """Tabela 1: acurácia de teste por condição e largura (média, desvio-padrão, mínimo, máximo, n).

    Serve para mostrar que os extremos de cada condição são comparáveis (seção 4.8).
    """
    tabela = (modelos.groupby(["condicao", "largura"])
              .agg(n=("acuracia_teste", "size"),
                   acuracia_media=("acuracia_teste", "mean"),
                   acuracia_dp=("acuracia_teste", "std"),
                   acuracia_min=("acuracia_teste", "min"),
                   acuracia_max=("acuracia_teste", "max"),
                   perda_media=("perda_teste", "mean"))
              .reset_index())
    return tabela.sort_values(["condicao", "largura"]).reset_index(drop=True)


def tabela_barreiras(barreiras: pd.DataFrame) -> pd.DataFrame:
    """Tabela 2: para C1, C2, C3 e C4 no teste, barreira de perda (média e IC), barreira de erro
    em p.p. (média e IC) e acurácia média do modelo médio.

    Colunas extras de apoio: acurácia média dos extremos, fração de pares linearmente conectados
    (barreira de erro < config.LIMIAR_CONECTADO_PP) e barreira de perda média no treino.
    """
    linhas = []
    for condicao in config.CONDICOES_PRINCIPAIS:
        teste = _teste(barreiras, condicao)
        if teste.empty:
            continue
        perda = ic_bootstrap(teste["barreira_perda"])
        erro = ic_bootstrap(teste["barreira_erro_pp"])
        treino = barreiras[(barreiras["conjunto"] == "treino") & (barreiras["condicao"] == condicao)]
        linhas.append({
            "condicao": condicao,
            "n_pares": len(teste),
            "barreira_perda": perda["media"], "barreira_perda_inf": perda["inf"],
            "barreira_perda_sup": perda["sup"],
            "barreira_erro_pp": erro["media"], "barreira_erro_pp_inf": erro["inf"],
            "barreira_erro_pp_sup": erro["sup"],
            "acuracia_extremos": float(((teste["acuracia_a"] + teste["acuracia_b"]) / 2).mean()),
            "acuracia_media": float(teste["acuracia_media"].mean()),
            "frac_conectados": float((teste["barreira_erro_pp"] < config.LIMIAR_CONECTADO_PP).mean()),
            "barreira_perda_treino": float(treino["barreira_perda"].mean()) if len(treino) else np.nan,
        })
    return pd.DataFrame(linhas)


def _parear(esquerda: pd.DataFrame, direita: pd.DataFrame, coluna_e: str, coluna_d: str):
    """Valores de duas tabelas alinhados pela coluna "par" (só os pares presentes nas duas)."""
    juntas = esquerda[["par", coluna_e]].merge(direita[["par", coluna_d]], on="par",
                                               suffixes=("_e", "_d")).sort_values("par")
    nome_e = coluna_e if coluna_e != coluna_d else coluna_e + "_e"
    nome_d = coluna_d if coluna_e != coluna_d else coluna_d + "_d"
    return juntas[nome_e].to_numpy(), juntas[nome_d].to_numpy()


def _linha(hipotese: str, comparacao: str, unidade: str, ic: dict | None, confirmada: bool,
           observacao: str = "") -> dict:
    if ic is None:
        return {"hipotese": hipotese, "comparacao": comparacao, "unidade": unidade,
                "estimativa": np.nan, "ic_inf": np.nan, "ic_sup": np.nan,
                "decisao": "sem dados", "observacao": observacao}
    return {"hipotese": hipotese, "comparacao": comparacao, "unidade": unidade,
            "estimativa": ic["media"], "ic_inf": ic["inf"], "ic_sup": ic["sup"],
            "decisao": "confirmada" if confirmada else "não confirmada", "observacao": observacao}


def tabela_hipoteses(barreiras: pd.DataFrame, comite: pd.DataFrame) -> pd.DataFrame:
    """Tabela 3: uma linha por hipótese, na ordem H1, H2, H3, H4 e, se houver linhas de C4, H5.

    Colunas: "hipotese", "comparacao", "unidade", "estimativa", "ic_inf", "ic_sup", "decisao"
    ("confirmada", "não confirmada" ou, se faltar a tabela de uma condição, "sem dados") e
    "observacao".

    Critérios (seção 2.4), todos só com conjunto == "teste":
      H1  ic_bootstrap(barreira_perda de C1); confirmada se ic_inf > 0.
      H2  ic_diferenca_independente(C1, C2) na barreira_perda;
          confirmada se ic_inf > 0 E a média de barreira_erro_pp de C2 < config.LIMIAR_CONECTADO_PP.
      H3  ic_diferenca_pareada(C1, C3) na barreira_perda, pareando por "par"; confirmada se ic_inf > 0.
      H4  ic_diferenca_pareada(acuracia_comite, acuracia_media de C3), pareando por "par";
          confirmada se ic_inf > 0.
      H5  só se houver linhas de C4: ic_diferenca_pareada(C1, C4) na barreira_perda;
          confirmada se ic_inf > 0 E a média de barreira_erro_pp de C4 < config.LIMIAR_CONECTADO_PP.
    """
    limiar = config.LIMIAR_CONECTADO_PP
    c1, c2, c3, c4 = (_teste(barreiras, c) for c in ("C1", "C2", "C3", "C4"))
    linhas = []

    # H1
    if len(c1):
        ic = ic_bootstrap(c1["barreira_perda"])
        obs = (f"barreira de erro média de C1 = {c1['barreira_erro_pp'].mean():.2f} p.p.; acurácia do "
               f"modelo médio {c1['acuracia_media'].mean():.4f}")
        if {"acuracia_a", "acuracia_b"} <= set(c1.columns):
            obs += f" x extremos {((c1['acuracia_a'] + c1['acuracia_b']) / 2).mean():.4f}"
        linhas.append(_linha("H1", "barreira de perda de C1", "nats", ic, ic["inf"] > 0, obs))
    else:
        linhas.append(_linha("H1", "barreira de perda de C1", "nats", None, False, "falta C1"))

    # H2
    if len(c1) and len(c2):
        ic = ic_diferenca_independente(c1["barreira_perda"], c2["barreira_perda"])
        erro_c2 = float(c2["barreira_erro_pp"].mean())
        obs = f"barreira de erro média de C2 = {erro_c2:.2f} p.p. (limiar {limiar:g} p.p.)"
        linhas.append(_linha("H2", "C1 − C2 (barreira de perda, independentes)", "nats", ic,
                             ic["inf"] > 0 and erro_c2 < limiar, obs))
    else:
        linhas.append(_linha("H2", "C1 − C2 (barreira de perda, independentes)", "nats", None, False,
                             "falta C1 ou C2"))

    # H3
    if len(c1) and len(c3):
        a, b = _parear(c1, c3, "barreira_perda", "barreira_perda")
        ic = ic_diferenca_pareada(a, b)
        obs = f"{len(a)} pares; barreira de erro média de C3 = {c3['barreira_erro_pp'].mean():.2f} p.p."
        linhas.append(_linha("H3", "C1 − C3 (barreira de perda, pareada)", "nats", ic, ic["inf"] > 0, obs))
    else:
        linhas.append(_linha("H3", "C1 − C3 (barreira de perda, pareada)", "nats", None, False,
                             "falta C1 ou C3"))

    # H4
    if len(c3) and comite is not None and len(comite):
        a, b = _parear(comite, c3, "acuracia_comite", "acuracia_media")
        ic = ic_diferenca_pareada(a, b)
        obs = f"{len(a)} pares; acurácia do comitê {a.mean():.4f} x modelo médio alinhado {b.mean():.4f}"
        linhas.append(_linha("H4", "comitê − modelo médio de C3 (acurácia, pareada)", "acurácia (0–1)",
                             ic, ic["inf"] > 0, obs))
    else:
        linhas.append(_linha("H4", "comitê − modelo médio de C3 (acurácia, pareada)", "acurácia (0–1)",
                             None, False, "falta C3 ou o comitê"))

    # H5 (emenda de 01/12): só se a C4 existir
    if len(c4):
        if len(c1):
            a, b = _parear(c1, c4, "barreira_perda", "barreira_perda")
            ic = ic_diferenca_pareada(a, b)
            erro_c4 = float(c4["barreira_erro_pp"].mean())
            obs = f"{len(a)} pares; barreira de erro média de C4 = {erro_c4:.2f} p.p. (limiar {limiar:g} p.p.)"
            linhas.append(_linha("H5", "C1 − C4 (barreira de perda, pareada)", "nats", ic,
                                 ic["inf"] > 0 and erro_c4 < limiar, obs))
        else:
            linhas.append(_linha("H5", "C1 − C4 (barreira de perda, pareada)", "nats", None, False, "falta C1"))

    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def _estilo(eixo) -> None:
    eixo.spines[["top", "right"]].set_visible(False)
    eixo.spines[["left", "bottom"]].set_color("#bbbbbb")
    eixo.tick_params(colors="#444444", labelsize=9)
    eixo.grid(True, color="#e6e6e6", linewidth=0.8)
    eixo.set_axisbelow(True)


def figura_curvas(curvas: pd.DataFrame, conjunto: str = "teste"):
    """Figura 1: perda (esquerda) e erro em p.p. (direita) em função de α, uma linha por
    condição (C1, C2, C3 e C4, a curva de Bézier, em que α é o t da curva), com a média dos
    pares e uma faixa (mínimo a máximo) da variação entre pares.

    Devolve a figura do matplotlib; salve com utils.salvar_figura(fig, "figura1_curvas").
    """
    dados = curvas[curvas["conjunto"] == conjunto].assign(erro_pp=lambda d: 100 * (1 - d["acuracia"]))
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for eixo, coluna, rotulo in ((eixos[0], "perda", "Perda (entropia cruzada)"),
                                 (eixos[1], "erro_pp", "Erro (%)")):
        for condicao in config.CONDICOES_PRINCIPAIS:
            parte = dados[dados["condicao"] == condicao]
            if parte.empty:
                continue
            por_alpha = parte.pivot_table(index="alpha", columns="par", values=coluna)
            cor = CORES[condicao]
            eixo.fill_between(por_alpha.index, por_alpha.min(axis=1), por_alpha.max(axis=1),
                              color=cor, alpha=0.18, linewidth=0)
            eixo.plot(por_alpha.index, por_alpha.mean(axis=1), color=cor, linewidth=2,
                      marker="o", markersize=3, label=NOMES[condicao])
        eixo.axvline(config.ALPHA_MEDIO, color="#999999", linewidth=0.8, linestyle=":")
        eixo.set_xlabel("α (posição no caminho; 0 = A, 1 = B)")
        eixo.set_ylabel(rotulo)
        eixo.set_xlim(0, 1)
        _estilo(eixo)
    alcas, rotulos = eixos[0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, frameon=False, fontsize=9, loc="outside lower center", ncol=len(rotulos))
    dataset = dados["dataset"].iloc[0] if len(dados) else ""
    fig.suptitle(f"Figura 1 · Perda e erro de {conjunto} ao longo do caminho entre A e B ({dataset}); "
                 "linha = média dos pares, faixa = mínimo a máximo", fontsize=10)
    return fig


def figura_acuracias(barreiras: pd.DataFrame, comite: pd.DataFrame):
    """Figura 2: para cada par de C1, acurácia de teste de A, de B, do modelo médio (C1),
    do modelo médio alinhado (C3) e do comitê."""
    c1, c3 = _teste(barreiras, "C1"), _teste(barreiras, "C3")
    tabela = c1[["par", "acuracia_a", "acuracia_b", "acuracia_media"]].rename(
        columns={"acuracia_media": "medio_c1"})
    if len(c3):
        tabela = tabela.merge(c3[["par", "acuracia_media"]].rename(columns={"acuracia_media": "medio_c3"}),
                              on="par", how="left")
    if comite is not None and len(comite):
        tabela = tabela.merge(comite[["par", "acuracia_comite"]], on="par", how="left")

    series = [("acuracia_a", "Modelo A", CORES["extremos"], "o", -0.24),
              ("acuracia_b", "Modelo B", CORES["extremos"], "s", -0.12),
              ("medio_c1", "Modelo médio sem alinhamento (C1)", CORES["C1"], "v", 0.0),
              ("medio_c3", "Modelo médio alinhado (C3)", CORES["C3"], "^", 0.12),
              ("acuracia_comite", "Comitê (média das saídas)", CORES["comite"], "D", 0.24)]
    fig, eixo = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    x = tabela["par"].to_numpy()
    for coluna, nome, cor, marcador, deslocamento in series:
        if coluna not in tabela:
            continue
        eixo.scatter(x + deslocamento, 100 * tabela[coluna], color=cor, marker=marcador, s=46,
                     edgecolors="white", linewidths=1, label=nome, zorder=3)
    eixo.set_xticks(x)
    eixo.set_xlabel("Par de C1")
    eixo.set_ylabel("Acurácia de teste (%)")
    _estilo(eixo)
    eixo.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    dataset = c1["dataset"].iloc[0] if len(c1) else ""
    fig.suptitle(f"Figura 2 · Acurácia por par: extremos, modelos médios e comitê ({dataset})", fontsize=10)
    return fig


def figura_largura(barreiras: pd.DataFrame):
    """Figura 3: barreira de perda de teste em função da largura, para "P5-C1" (sem
    alinhamento) e "P5-C3" (com alinhamento): média e pontos dos pares, eixo x em log2."""
    nomes = {"P5-C1": "Sem alinhamento", "P5-C3": "Com alinhamento (weight matching)"}
    fig, eixo = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    larguras = []
    for condicao in config.CONDICOES_P5:
        parte = _teste(barreiras, condicao)
        if parte.empty:
            continue
        cor = CORES[condicao]
        eixo.scatter(parte["largura"], parte["barreira_perda"], color=cor, alpha=0.45, s=22,
                     edgecolors="none", zorder=2)
        medias = parte.groupby("largura")["barreira_perda"].mean()
        eixo.plot(medias.index, medias.values, color=cor, linewidth=2, marker="o", markersize=6,
                  label=nomes[condicao], zorder=3)
        larguras.extend(medias.index)
    eixo.set_xscale("log", base=2)
    if larguras:
        ticks = sorted(set(larguras))
        eixo.set_xticks(ticks)
        eixo.set_xticklabels([str(int(t)) for t in ticks])
    eixo.set_xlabel("Neurônios por camada oculta (escala log2)")
    eixo.set_ylabel("Barreira de perda de teste (nats)")
    _estilo(eixo)
    eixo.legend(frameon=False, fontsize=9)
    fig.suptitle("Figura 3 · Barreira em função da largura (linha = média, pontos = pares)", fontsize=10)
    return fig


# ---------------------------------------------------------------------------
# Tudo de uma vez
# ---------------------------------------------------------------------------
def gerar_relatorio(dataset: str = config.DATASET_PRINCIPAL, salvar: bool = True,
                    fechar_figuras: bool = False) -> dict:
    """Gera as Tabelas 1 a 3 e as Figuras 1 a 3 de um dataset, com o que estiver disponível.

    Salva em dir_tabelas() como tabela1_modelos_<dataset>.csv, tabela2_barreiras_<dataset>.csv
    e tabela3_hipoteses_<dataset>.csv, e em dir_figuras() como figura1_curvas_<dataset>,
    figura2_acuracias_<dataset> e figura3_largura_<dataset> (PNG e PDF). Os nomes não começam
    pelos tipos de config.COLUNAS, então nunca se misturam com as tabelas das frentes.

    Devolve {"tabelas": {...}, "figuras": {...}, "faltando": [...]}.
    """
    resultados = carregar_resultados(dataset)
    tabelas, figuras, faltando = {}, {}, []

    if "modelos" in resultados:
        tabelas["tabela1_modelos"] = tabela_modelos(resultados["modelos"])
    else:
        faltando.append("modelos (Tabela 1)")

    barreiras, comite = resultados.get("barreiras"), resultados.get("comite")
    if barreiras is not None:
        tabelas["tabela2_barreiras"] = tabela_barreiras(barreiras)
        tabelas["tabela3_hipoteses"] = tabela_hipoteses(barreiras, comite)
        if len(_teste(barreiras, "C1")):
            figuras["figura2_acuracias"] = figura_acuracias(barreiras, comite)
        if barreiras["condicao"].isin(config.CONDICOES_P5).any():
            figuras["figura3_largura"] = figura_largura(barreiras)
        else:
            faltando.append("P5 (Figura 3)")
    else:
        faltando.append("barreiras (Tabelas 2 e 3, Figuras 2 e 3)")
    if comite is None:
        faltando.append("comite (H4)")

    if "curvas" in resultados:
        figuras["figura1_curvas"] = figura_curvas(resultados["curvas"])
    else:
        faltando.append("curvas (Figura 1)")

    if salvar:
        for nome, tabela in tabelas.items():
            tabela.to_csv(config.dir_tabelas() / f"{nome}_{dataset}.csv", index=False)
        for nome, figura in figuras.items():
            salvar_figura(figura, f"{nome}_{dataset}")
    if fechar_figuras:
        for figura in figuras.values():
            plt.close(figura)
    return {"tabelas": tabelas, "figuras": figuras, "faltando": faltando}

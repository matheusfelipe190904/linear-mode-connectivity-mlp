"""F5: leitura das tabelas, Tabelas 1 e 2, figuras e gerar_relatorio.

Complementa tests/test_analise.py. Monta tabelas sintéticas no formato de config.COLUNAS,
grava com utils.salvar_tabela (como as outras frentes fazem) e roda a análise inteira.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src import analise, config  # noqa: E402
from src.utils import salvar_tabela  # noqa: E402

# barreira de perda típica (nats) de cada condição nos dados sintéticos
BARREIRA = {"C1": 0.8, "C2": 0.01, "C3": 0.15, "C4": 0.02, "P5-C1": None, "P5-C3": None}


def _par(rng, dataset, condicao, largura, par, barreira_perda):
    """Curvas e barreiras de um par, com um morro de altura `barreira_perda` no meio."""
    curvas, barreiras = [], []
    ident = {"dataset": dataset, "condicao": condicao, "largura": largura, "par": par,
             "id_a": f"{dataset}-a{par}", "id_b": f"{dataset}-b{par}"}
    for conjunto, base in (("teste", 0.33), ("treino", 0.20)):
        perda_a, perda_b = base + rng.normal(0, 0.01), base + rng.normal(0, 0.01)
        alphas = np.array(config.ALPHAS)
        b = max(barreira_perda + rng.normal(0, 0.02 * barreira_perda), 0)
        perda = (1 - alphas) * perda_a + alphas * perda_b + b * 4 * alphas * (1 - alphas)
        acuracia = np.clip(0.89 - 0.5 * (perda - perda.min()), 0, 1)
        for alpha, p, acc in zip(alphas, perda, acuracia):
            curvas.append({**ident, "conjunto": conjunto, "alpha": alpha, "perda": p, "acuracia": acc})
        erro = 100 * (1 - acuracia)
        reta = (1 - alphas) * erro[0] + alphas * erro[-1]
        barreiras.append({**ident, "conjunto": conjunto,
                          "barreira_perda": float(np.max(perda - ((1 - alphas) * perda[0] + alphas * perda[-1]))),
                          "barreira_erro_pp": float(max(0, np.max(erro - reta))),
                          "perda_a": perda[0], "perda_b": perda[-1], "perda_media": perda[10],
                          "acuracia_a": acuracia[0], "acuracia_b": acuracia[-1], "acuracia_media": acuracia[10]})
    return curvas, barreiras


def gravar_resultados_sinteticos(dataset="fashion_mnist", condicoes=("C1", "C2", "C3", "C4"), com_p5=True,
                                 semente=0):
    """Grava modelos_, curvas_, barreiras_ e comite_ de um dataset na pasta de tabelas."""
    rng = np.random.default_rng(semente)
    for condicao in ("C1", "C2"):
        modelos = pd.DataFrame([{**spec, "perda_teste": 0.33 + rng.normal(0, 0.01),
                                 "acuracia_teste": 0.89 + rng.normal(0, 0.003), "perda_treino": 0.2,
                                 "acuracia_treino": 0.93, "tempo_s": 17.0}
                                for spec in config.especificacoes(condicao, dataset)])
        salvar_tabela(modelos, "modelos", dataset, condicao)

    for condicao in condicoes:
        curvas, barreiras = [], []
        for par in range(10):
            c, b = _par(rng, dataset, condicao, 512, par, BARREIRA[condicao])
            curvas += c
            barreiras += b
        salvar_tabela(pd.DataFrame(curvas), "curvas", dataset, condicao)
        salvar_tabela(pd.DataFrame(barreiras), "barreiras", dataset, condicao)

    if com_p5:
        curvas, barreiras = [], []
        for largura in config.LARGURAS_P5:
            for condicao, escala in (("P5-C1", 2.0), ("P5-C3", 0.3)):
                for par in range(3):
                    c, b = _par(rng, dataset, condicao, largura, par, escala / np.log2(largura))
                    curvas += c
                    barreiras += b
        salvar_tabela(pd.DataFrame(curvas), "curvas", dataset, "P5")
        salvar_tabela(pd.DataFrame(barreiras), "barreiras", dataset, "P5")

    comite = pd.DataFrame([{"dataset": dataset, "largura": 512, "par": par, "id_a": f"{dataset}-a{par}",
                            "id_b": f"{dataset}-b{par}", "perda_comite": 0.30,
                            "acuracia_comite": 0.90 + rng.normal(0, 0.002)} for par in range(10)])
    salvar_tabela(comite, "comite", dataset)


@pytest.fixture(autouse=True)
def fechar_figuras():
    yield
    plt.close("all")


# --- leitura ---------------------------------------------------------------
def test_carregar_resultados_nao_mistura_datasets():
    gravar_resultados_sinteticos("fashion_mnist")
    gravar_resultados_sinteticos("mnist", condicoes=("C1",), com_p5=False, semente=1)
    fashion, mnist = analise.carregar_resultados("fashion_mnist"), analise.carregar_resultados("mnist")
    assert set(fashion) == {"modelos", "curvas", "barreiras", "comite"}
    assert set(fashion["barreiras"]["dataset"]) == {"fashion_mnist"}
    assert set(mnist["barreiras"]["dataset"]) == {"mnist"}
    assert set(fashion["barreiras"]["condicao"]) == {"C1", "C2", "C3", "C4", "P5-C1", "P5-C3"}
    assert set(mnist["barreiras"]["condicao"]) == {"C1"}


def test_carregar_resultados_sem_tabelas():
    assert analise.carregar_resultados("fashion_mnist") == {}


# --- tabelas 1 e 2 ---------------------------------------------------------
def test_tabela_modelos():
    gravar_resultados_sinteticos()
    tabela = analise.tabela_modelos(analise.carregar_resultados()["modelos"])
    assert list(tabela["condicao"]) == ["C1", "C2"]
    assert (tabela["n"] == 20).all()
    assert (tabela["acuracia_min"] <= tabela["acuracia_media"]).all()
    assert (tabela["acuracia_media"] <= tabela["acuracia_max"]).all()


def test_tabela_barreiras_usa_so_o_teste():
    gravar_resultados_sinteticos()
    barreiras = analise.carregar_resultados()["barreiras"]
    # treino absurdo não pode mudar as colunas principais
    barreiras.loc[barreiras["conjunto"] == "treino", "barreira_perda"] = 1e6
    tabela = analise.tabela_barreiras(barreiras).set_index("condicao")
    assert list(tabela.index) == ["C1", "C2", "C3", "C4"]
    assert (tabela["n_pares"] == 10).all()
    assert (tabela["barreira_perda_inf"] <= tabela["barreira_perda"]).all()
    assert (tabela["barreira_perda"] <= tabela["barreira_perda_sup"]).all()
    assert tabela.loc["C1", "barreira_perda"] == pytest.approx(0.8, rel=0.05)
    assert tabela.loc["C1", "barreira_perda_treino"] == pytest.approx(1e6)
    assert tabela.loc["C2", "frac_conectados"] == 1.0


def test_hipoteses_com_condicao_faltando():
    gravar_resultados_sinteticos(condicoes=("C1", "C2"))
    res = analise.carregar_resultados()
    tabela = analise.tabela_hipoteses(res["barreiras"], res["comite"]).set_index("hipotese")
    assert list(tabela.index) == ["H1", "H2", "H3", "H4"]
    assert tabela.loc["H3", "decisao"] == "sem dados" and tabela.loc["H4", "decisao"] == "sem dados"
    assert tabela.loc["H1", "decisao"] == "confirmada"


def test_hipoteses_pareiam_pela_coluna_par():
    gravar_resultados_sinteticos()
    res = analise.carregar_resultados()
    embaralhada = res["barreiras"].sample(frac=1, random_state=0)
    a = analise.tabela_hipoteses(res["barreiras"], res["comite"])
    b = analise.tabela_hipoteses(embaralhada, res["comite"].iloc[::-1])
    pd.testing.assert_frame_equal(a, b)


# --- figuras e relatório ---------------------------------------------------
def test_figuras_tem_uma_serie_por_condicao():
    gravar_resultados_sinteticos()
    res = analise.carregar_resultados()
    fig1 = analise.figura_curvas(res["curvas"])
    assert [len(eixo.get_lines()) for eixo in fig1.axes] == [5, 5]   # 4 condições + linha de α = 0,5
    fig2 = analise.figura_acuracias(res["barreiras"], res["comite"])
    assert len(fig2.axes[0].collections) == 5
    fig3 = analise.figura_largura(res["barreiras"])
    assert len(fig3.axes[0].get_lines()) == 2


def test_gerar_relatorio_completo():
    gravar_resultados_sinteticos()
    saida = analise.gerar_relatorio("fashion_mnist", fechar_figuras=True)
    assert saida["faltando"] == []
    assert list(saida["tabelas"]["tabela3_hipoteses"]["hipotese"]) == ["H1", "H2", "H3", "H4", "H5"]
    assert (saida["tabelas"]["tabela3_hipoteses"]["decisao"] == "confirmada").all()
    for nome in ("tabela1_modelos", "tabela2_barreiras", "tabela3_hipoteses"):
        assert (config.dir_tabelas() / f"{nome}_fashion_mnist.csv").exists()
    for nome in ("figura1_curvas", "figura2_acuracias", "figura3_largura"):
        assert (config.dir_figuras() / f"{nome}_fashion_mnist.png").exists()
        assert (config.dir_figuras() / f"{nome}_fashion_mnist.pdf").exists()
    # as tabelas finais não podem ser relidas como tabelas das frentes
    assert set(analise.carregar_resultados("fashion_mnist")["barreiras"]["condicao"]) == \
        {"C1", "C2", "C3", "C4", "P5-C1", "P5-C3"}


def test_gerar_relatorio_parcial_mnist():
    gravar_resultados_sinteticos("mnist", condicoes=("C1", "C2"), com_p5=False)
    saida = analise.gerar_relatorio("mnist", fechar_figuras=True)
    assert "P5 (Figura 3)" in saida["faltando"]
    assert "figura3_largura" not in saida["figuras"]
    assert list(saida["tabelas"]["tabela3_hipoteses"]["hipotese"]) == ["H1", "H2", "H3", "H4"]

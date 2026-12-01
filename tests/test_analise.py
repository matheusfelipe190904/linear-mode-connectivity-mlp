"""Contrato da F5 (src/analise.py). Fica PENDENTE até as funções serem implementadas."""

import numpy as np
import pandas as pd
import pytest

from src.analise import ic_bootstrap, ic_diferenca_independente, ic_diferenca_pareada, tabela_hipoteses


# --- bootstrap -------------------------------------------------------------
def test_ic_de_valores_constantes():
    resultado = ic_bootstrap(np.full(10, 3.0))
    assert resultado["media"] == pytest.approx(3.0)
    assert resultado["inf"] == pytest.approx(3.0) and resultado["sup"] == pytest.approx(3.0)


def test_ic_ordenado_e_centrado_na_media():
    valores = np.random.default_rng(0).normal(1.0, 0.5, size=10)
    resultado = ic_bootstrap(valores)
    assert resultado["inf"] <= resultado["media"] <= resultado["sup"]
    assert resultado["media"] == pytest.approx(valores.mean())


def test_ic_reprodutivel():
    valores = np.random.default_rng(0).normal(size=10)
    assert ic_bootstrap(valores, semente=1) == ic_bootstrap(valores, semente=1)


def test_ic_estreita_com_mais_dados():
    rng = np.random.default_rng(0)
    pequeno, grande = ic_bootstrap(rng.normal(size=10)), ic_bootstrap(rng.normal(size=1000))
    assert grande["sup"] - grande["inf"] < pequeno["sup"] - pequeno["inf"]


def test_diferenca_pareada():
    a = np.random.default_rng(0).normal(size=10)
    resultado = ic_diferenca_pareada(a + 1.0, a)
    assert resultado["media"] == pytest.approx(1.0)
    assert resultado["inf"] == pytest.approx(1.0) and resultado["sup"] == pytest.approx(1.0)


def test_diferenca_independente():
    rng = np.random.default_rng(0)
    resultado = ic_diferenca_independente(rng.normal(5, 0.1, size=10), rng.normal(0, 0.1, size=12))
    assert 4 < resultado["inf"] <= resultado["media"] <= resultado["sup"] < 6


# --- tabela de hipóteses ---------------------------------------------------
def barreiras_sinteticas(c3_igual_c1=False, erro_c2_pp=0.5):
    rng = np.random.default_rng(0)
    linhas = []
    for par in range(10):
        c1 = 1.0 + rng.normal(0, 0.01)
        valores = {"C1": (c1, 30.0), "C2": (0.01 + rng.normal(0, 0.001), erro_c2_pp),
                   "C3": (c1 if c3_igual_c1 else 0.05 + rng.normal(0, 0.005), 3.0)}
        for condicao, (perda, erro_pp) in valores.items():
            linhas.append({"dataset": "sintetico", "condicao": condicao, "largura": 512, "par": par,
                           "conjunto": "teste", "barreira_perda": perda, "barreira_erro_pp": erro_pp,
                           "acuracia_media": 0.88 if condicao == "C3" else 0.50})
            # linhas de treino absurdas: não podem influenciar nenhuma decisão
            linhas.append({**linhas[-1], "conjunto": "treino", "barreira_perda": -100.0,
                           "barreira_erro_pp": 99.0, "acuracia_media": 0.0})
    return pd.DataFrame(linhas)


def comite_sintetico():
    return pd.DataFrame([{"dataset": "sintetico", "largura": 512, "par": par, "id_a": f"a{par}",
                          "id_b": f"b{par}", "perda_comite": 0.30, "acuracia_comite": 0.90}
                         for par in range(10)])


def test_hipoteses_todas_confirmadas():
    tabela = tabela_hipoteses(barreiras_sinteticas(), comite_sintetico())
    assert list(tabela["hipotese"]) == ["H1", "H2", "H3", "H4"]
    assert {"hipotese", "comparacao", "estimativa", "ic_inf", "ic_sup", "decisao"} <= set(tabela.columns)
    assert (tabela["decisao"] == "confirmada").all()


def test_h3_nao_confirmada_quando_o_alinhamento_nao_muda_nada():
    tabela = tabela_hipoteses(barreiras_sinteticas(c3_igual_c1=True), comite_sintetico()).set_index("hipotese")
    assert tabela.loc["H3", "decisao"] == "não confirmada"


def test_h2_exige_erro_de_c2_abaixo_do_limiar():
    tabela = tabela_hipoteses(barreiras_sinteticas(erro_c2_pp=5.0), comite_sintetico()).set_index("hipotese")
    assert tabela.loc["H2", "decisao"] == "não confirmada"


def barreiras_com_curva(barreira_c4, erro_c4_pp):
    barreiras = barreiras_sinteticas()
    c4 = barreiras[barreiras["condicao"] == "C1"].assign(condicao="C4")
    teste = c4["conjunto"] == "teste"
    c4.loc[teste, "barreira_perda"] = barreira_c4
    c4.loc[teste, "barreira_erro_pp"] = erro_c4_pp
    return pd.concat([barreiras, c4], ignore_index=True)


def test_h5_confirmada_com_a_curva_de_bezier():
    tabela = tabela_hipoteses(barreiras_com_curva(0.02, 0.5), comite_sintetico())
    assert list(tabela["hipotese"]) == ["H1", "H2", "H3", "H4", "H5"]
    assert tabela.set_index("hipotese").loc["H5", "decisao"] == "confirmada"


def test_h5_exige_erro_da_curva_abaixo_do_limiar():
    tabela = tabela_hipoteses(barreiras_com_curva(0.02, 5.0), comite_sintetico()).set_index("hipotese")
    assert tabela.loc["H5", "decisao"] == "não confirmada"

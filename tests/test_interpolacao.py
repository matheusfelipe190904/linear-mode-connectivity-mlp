"""Contrato da F3 (src/interpolacao.py). Fica PENDENTE até as funções serem implementadas."""

import numpy as np
import pytest
import torch

from src import config
from src.interpolacao import avaliar_par, barreira, comite, curva, interpolar
from src.modelos import avaliar_pesos, modelo_de_pesos


# --- interpolar ------------------------------------------------------------
def test_interpolar_extremos_e_meio(par_aleatorio):
    a, b = par_aleatorio
    for k in a:
        assert torch.allclose(interpolar(a, b, 0.0)[k], a[k])
        assert torch.allclose(interpolar(a, b, 1.0)[k], b[k])
        assert torch.allclose(interpolar(a, b, 0.5)[k], (a[k] + b[k]) / 2)


def test_interpolar_nao_altera_as_entradas(par_aleatorio):
    a, b = par_aleatorio
    copia_a, copia_b = {k: v.clone() for k, v in a.items()}, {k: v.clone() for k, v in b.items()}
    meio = interpolar(a, b, 0.3)
    for k in meio:
        meio[k].add_(1.0)  # mexer no resultado também não pode alterar as entradas
    assert all(torch.equal(a[k], copia_a[k]) and torch.equal(b[k], copia_b[k]) for k in a)


# --- barreira --------------------------------------------------------------
@pytest.mark.parametrize("valores, esperado", [
    ([1.0, 3.0, 1.0], 2.0),   # pico no meio
    ([1.0, 1.5, 2.0], 0.0),   # reta: sem barreira
    ([1.0, 0.5, 1.0], 0.0),   # vale: a barreira não fica negativa
    ([1.0, 2.5, 2.0], 1.0),   # extremos diferentes: a reta vale 1,5 no meio
])
def test_barreira_valores_conhecidos(valores, esperado):
    assert barreira([0.0, 0.5, 1.0], valores) == pytest.approx(esperado)


def test_barreira_na_grade_completa():
    alphas = np.array(config.ALPHAS)
    valores = 1 + 4 * alphas * (1 - alphas)   # parábola: excesso máximo 1 em α = 0,5
    assert barreira(alphas, valores) == pytest.approx(1.0)


# --- curva -----------------------------------------------------------------
def test_curva_formato_e_extremos(par_aleatorio, dados_sinteticos):
    a, b = par_aleatorio
    X, y = dados_sinteticos["X_teste"], dados_sinteticos["y_teste"]
    tabela = curva(a, b, X, y)
    assert {"alpha", "perda", "acuracia"} <= set(tabela.columns)
    assert tabela["alpha"].tolist() == pytest.approx(list(config.ALPHAS))
    ra, rb = avaliar_pesos(a, X, y), avaliar_pesos(b, X, y)
    assert tabela["perda"].iloc[0] == pytest.approx(ra["perda"])
    assert tabela["perda"].iloc[-1] == pytest.approx(rb["perda"])
    assert tabela["acuracia"].iloc[0] == pytest.approx(ra["acuracia"])


def test_curva_de_um_modelo_com_ele_mesmo_e_plana(par_aleatorio, dados_sinteticos):
    a, _ = par_aleatorio
    tabela = curva(a, a, dados_sinteticos["X_teste"], dados_sinteticos["y_teste"])
    assert np.allclose(tabela["perda"], tabela["perda"].iloc[0], atol=1e-5)
    assert barreira(tabela["alpha"], tabela["perda"]) == pytest.approx(0.0, abs=1e-5)


# --- comite ----------------------------------------------------------------
def test_comite_de_modelos_identicos(par_aleatorio, dados_sinteticos):
    a, _ = par_aleatorio
    X, y = dados_sinteticos["X_teste"], dados_sinteticos["y_teste"]
    resultado, sozinho = comite([a, a], X, y), avaliar_pesos(a, X, y)
    assert resultado["perda"] == pytest.approx(sozinho["perda"], rel=1e-5)
    assert resultado["acuracia"] == pytest.approx(sozinho["acuracia"])


def test_comite_e_a_media_das_probabilidades(par_aleatorio, dados_sinteticos):
    a, b = par_aleatorio
    X, y = dados_sinteticos["X_teste"], dados_sinteticos["y_teste"]
    with torch.no_grad():
        p = (modelo_de_pesos(a)(X).softmax(dim=1) + modelo_de_pesos(b)(X).softmax(dim=1)) / 2
    perda_esperada = -torch.log(p[torch.arange(len(y)), y]).mean().item()
    acuracia_esperada = (p.argmax(dim=1) == y).float().mean().item()
    resultado = comite([a, b], X, y)
    assert resultado["perda"] == pytest.approx(perda_esperada, rel=1e-4)
    assert resultado["acuracia"] == pytest.approx(acuracia_esperada)


# --- avaliar_par -----------------------------------------------------------
def test_avaliar_par(par_aleatorio, dados_sinteticos):
    a, b = par_aleatorio
    d = dados_sinteticos
    conjuntos = {"teste": (d["X_teste"], d["y_teste"]), "treino": (d["X_treino"][:100], d["y_treino"][:100])}
    curvas, barreiras = avaliar_par(a, b, conjuntos)

    assert {"conjunto", "alpha", "perda", "acuracia"} <= set(curvas.columns)
    assert len(curvas) == 2 * len(config.ALPHAS) and set(curvas["conjunto"]) == {"teste", "treino"}
    colunas = {"conjunto", "barreira_perda", "barreira_erro_pp", "perda_a", "perda_b", "perda_media",
               "acuracia_a", "acuracia_b", "acuracia_media"}
    assert colunas <= set(barreiras.columns) and len(barreiras) == 2
    assert (barreiras["barreira_perda"] >= 0).all() and (barreiras["barreira_erro_pp"] >= 0).all()

    linha = barreiras.set_index("conjunto").loc["teste"]
    teste = curvas[curvas["conjunto"] == "teste"].set_index("alpha")
    assert linha["perda_media"] == pytest.approx(teste.loc[config.ALPHA_MEDIO, "perda"])
    assert linha["acuracia_a"] == pytest.approx(teste.loc[0.0, "acuracia"])
    assert linha["barreira_erro_pp"] == pytest.approx(barreira(teste.index, 100 * (1 - teste["acuracia"])))

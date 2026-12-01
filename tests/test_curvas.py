"""Contrato do extra C4 (src/curvas.py): curva de Bézier entre os modelos de um par."""

import dataclasses

import pytest
import torch

from src import config, curvas
from src.config import TREINO
from src.curvas import avaliar_curva, pesos_na_curva, treinar_curva
from src.modelos import avaliar_pesos, criar_mlp
from src.treino import treinar_condicao, treinar_modelo
from src.utils import checkpoint_existe

CFG_CURTA = dataclasses.replace(TREINO, epocas=3, tamanho_lote=50)
CFG_EXTREMOS = dataclasses.replace(TREINO, epocas=15, tamanho_lote=50)   # extremos bem treinados: a reta tem barreira


def spec(semente_init, semente_dados, largura=32):
    return {"id": "sintetico-C1-m00", "dataset": "sintetico", "condicao": "C1", "indice": 0,
            "largura": largura, "semente_init": semente_init, "semente_dados": semente_dados}


@pytest.fixture
def extremos(dados_sinteticos):
    """Dois modelos pequenos treinados com inicializações diferentes, como um par de C1."""
    a, _ = treinar_modelo(spec(1, 2), dados_sinteticos, CFG_EXTREMOS)
    b, _ = treinar_modelo(spec(3, 4), dados_sinteticos, CFG_EXTREMOS)
    return a, b


def meio_da_reta(a, b):
    return {k: (a[k] + b[k]) / 2 for k in a}


def test_curva_passa_pelos_extremos(extremos):
    a, b = extremos
    controle = criar_mlp(32, 9).state_dict()
    assert all(torch.allclose(pesos_na_curva(a, controle, b, 0.0)[k], a[k]) for k in a)
    assert all(torch.allclose(pesos_na_curva(a, controle, b, 1.0)[k], b[k]) for k in a)


def test_controle_no_meio_da_a_reta(extremos):
    a, b = extremos
    for t in (0.25, 0.5, 0.8):
        ponto = pesos_na_curva(a, meio_da_reta(a, b), b, t)
        assert all(torch.allclose(ponto[k], (1 - t) * a[k] + t * b[k], atol=1e-6) for k in a)


def test_treinar_curva_devolve_o_controle_e_nao_mexe_nos_extremos(extremos, dados_sinteticos):
    a, b = extremos
    copia_a, copia_b = {k: v.clone() for k, v in a.items()}, {k: v.clone() for k, v in b.items()}
    controle, historico = treinar_curva(a, b, dados_sinteticos, 1, 2, CFG_CURTA)
    assert set(controle) == set(a)
    assert all(controle[k].shape == a[k].shape and controle[k].device.type == "cpu" for k in a)
    assert not any(controle[k].requires_grad for k in a)
    assert len(historico["perda_treino"]) == CFG_CURTA.epocas and historico["tempo_s"] >= 0
    assert all(torch.equal(a[k], copia_a[k]) and torch.equal(b[k], copia_b[k]) for k in a)


def test_treinar_curva_reprodutivel(extremos, dados_sinteticos):
    a, b = extremos
    torch.manual_seed(0)
    c1, _ = treinar_curva(a, b, dados_sinteticos, 1, 2, CFG_CURTA)
    torch.manual_seed(999)   # o gerador global não pode influenciar
    c2, _ = treinar_curva(a, b, dados_sinteticos, 1, 2, CFG_CURTA)
    assert all(torch.equal(c1[k], c2[k]) for k in c1)


def test_curva_treinada_tem_perda_menor_que_a_reta_no_meio(extremos, dados_sinteticos):
    a, b = extremos
    controle, _ = treinar_curva(a, b, dados_sinteticos, 1, 2, CFG_CURTA)
    X, y = dados_sinteticos["X_treino"], dados_sinteticos["y_treino"]
    na_curva = avaliar_pesos(pesos_na_curva(a, controle, b, 0.5), X, y)["perda"]
    na_reta = avaliar_pesos(meio_da_reta(a, b), X, y)["perda"]
    assert na_curva < na_reta


def test_avaliar_curva(extremos, dados_sinteticos):
    # Depende de interpolacao.barreira (F3): fica PENDENTE até ela existir.
    a, b = extremos
    d = dados_sinteticos
    conjuntos = {"teste": (d["X_teste"], d["y_teste"]), "treino": (d["X_treino"][:100], d["y_treino"][:100])}
    curvas_df, barreiras = avaliar_curva(a, meio_da_reta(a, b), b, conjuntos)
    assert len(curvas_df) == 2 * len(config.ALPHAS) and set(curvas_df["conjunto"]) == {"teste", "treino"}
    colunas = {"conjunto", "barreira_perda", "barreira_erro_pp", "perda_a", "perda_b", "perda_media",
               "acuracia_a", "acuracia_b", "acuracia_media"}
    assert colunas <= set(barreiras.columns) and len(barreiras) == 2
    assert (barreiras["barreira_perda"] >= 0).all()
    # Com o controle no meio, a curva é a reta: o ponto t = 0,5 é o modelo médio.
    teste = barreiras.set_index("conjunto").loc["teste"]
    esperado = avaliar_pesos(meio_da_reta(a, b), d["X_teste"], d["y_teste"])["perda"]
    assert teste["perda_media"] == pytest.approx(esperado, rel=1e-5)


def test_treinar_curvas_retoma_e_recusa_outra_config(dados_sinteticos, monkeypatch):
    dados = {**dados_sinteticos, "dataset": config.DATASET_PRINCIPAL}
    treinar_condicao("C1", dados, CFG_CURTA)   # os extremos (checkpoints de C1)
    resumo = curvas.treinar_curvas(dados, CFG_CURTA)
    assert len(resumo) == len(config.pares("C4"))
    assert all(checkpoint_existe(id_ponto) for id_ponto in resumo["id_curva"])

    def nao_pode_treinar(*args, **kwargs):
        raise AssertionError("treinou de novo uma curva que já tinha checkpoint")

    monkeypatch.setattr(curvas, "treinar_curva", nao_pode_treinar)
    curvas.treinar_curvas(dados, CFG_CURTA)
    with pytest.raises(ValueError, match="pré-registro"):
        curvas.treinar_curvas(dados, dataclasses.replace(CFG_CURTA, epocas=4))

"""Testes dos módulos comuns (config, dados, modelos, utils). Passam desde o início."""

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.dados import conjuntos_avaliacao, iterar_lotes, preparar_tensores
from src.modelos import (MLP, avaliar, avaliar_pesos, camadas_de, criar_mlp, modelo_de_pesos,
                         numero_parametros, state_dict_de)
from src.utils import carregar_checkpoint, checkpoint_existe, ler_tabelas, salvar_checkpoint, salvar_tabela


# --- modelos ---------------------------------------------------------------
def test_mlp_formato_e_parametros():
    modelo = MLP(512)
    assert modelo(torch.zeros(5, 784)).shape == (5, 10)
    assert numero_parametros(modelo) == 932_362


def test_criar_mlp_depende_so_da_semente():
    a, b, c = criar_mlp(64, 7), criar_mlp(64, 7), criar_mlp(64, 8)
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert not torch.equal(a.camadas[0].weight, c.camadas[0].weight)


def test_criar_mlp_nao_mexe_no_gerador_global():
    torch.manual_seed(123)
    esperado = torch.rand(3)
    torch.manual_seed(123)
    criar_mlp(64, 7)
    modelo_de_pesos(criar_mlp(16, 1).state_dict())
    assert torch.equal(torch.rand(3), esperado)


def test_camadas_ida_e_volta():
    sd = criar_mlp(16, 0).state_dict()
    camadas = camadas_de(sd)
    assert len(camadas) == 4
    assert camadas[0][0].shape == (16, 784) and camadas[-1][0].shape == (10, 16)
    modelo = modelo_de_pesos(state_dict_de(camadas))
    assert modelo.largura == 16
    assert all(torch.equal(modelo.state_dict()[k], sd[k]) for k in sd)


def test_avaliar_nao_depende_do_lote(dados_sinteticos):
    modelo = criar_mlp(16, 0)
    X, y = dados_sinteticos["X_teste"], dados_sinteticos["y_teste"]
    r1 = avaliar(modelo, X, y, tamanho_lote=7)
    r2 = avaliar(modelo, X, y, tamanho_lote=1000)
    assert 0 <= r1["acuracia"] <= 1 and r1["perda"] > 0
    assert r1 == pytest.approx(r2)
    assert avaliar_pesos(modelo.state_dict(), X, y) == pytest.approx(r2)


# --- dados -----------------------------------------------------------------
def test_iterar_lotes_cobre_tudo_e_reproduz():
    X, y = torch.arange(10).float().unsqueeze(1), torch.arange(10)
    lotes = list(iterar_lotes(X, y, 3, torch.Generator().manual_seed(0)))
    assert [len(rotulos) for _, rotulos in lotes] == [3, 3, 3, 1]
    ordem = torch.cat([rotulos for _, rotulos in lotes])
    assert sorted(ordem.tolist()) == list(range(10))
    mesma = torch.cat([r for _, r in iterar_lotes(X, y, 3, torch.Generator().manual_seed(0))])
    outra = torch.cat([r for _, r in iterar_lotes(X, y, 3, torch.Generator().manual_seed(1))])
    assert torch.equal(ordem, mesma) and not torch.equal(ordem, outra)


def test_preparar_tensores():
    gerador = torch.Generator().manual_seed(0)
    imagens = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8, generator=gerador)
    rotulos = torch.randint(0, 10, (100,), generator=gerador)
    dados = preparar_tensores(imagens, rotulos, imagens[:20], rotulos[:20], n_validacao=10, semente=0, dispositivo="cpu")
    assert dados["X_treino"].shape == (90, 784) and dados["X_val"].shape == (10, 784)
    assert dados["X_teste"].shape == (20, 784)
    assert dados["X_treino"].dtype == torch.float32 and dados["y_treino"].dtype == torch.int64
    assert abs(dados["X_treino"].mean().item()) < 1e-4 and abs(dados["X_treino"].std().item() - 1) < 1e-4


def test_conjuntos_avaliacao(dados_sinteticos):
    conjuntos = conjuntos_avaliacao(dados_sinteticos)
    assert set(conjuntos) == set(config.CONJUNTOS)
    X, y = conjuntos["treino"]
    assert len(X) == len(y) == min(config.N_TREINO_AVALIACAO, len(dados_sinteticos["X_treino"]))


# --- config ----------------------------------------------------------------
def test_especificacoes():
    c1, c2, p5 = config.especificacoes("C1"), config.especificacoes("C2"), config.especificacoes("P5")
    assert len(c1) == len(c2) == 20
    assert len({s["semente_init"] for s in c1}) == 20   # C1: inicializações diferentes
    assert len({s["semente_init"] for s in c2}) == 1    # C2: mesma inicialização
    assert len({s["semente_dados"] for s in c2}) == 20  # ...e ordens diferentes
    assert len(p5) == config.MODELOS_POR_LARGURA_P5 * (len(config.LARGURAS_P5) - 1)
    ids = [s["id"] for s in c1 + c2 + p5]
    assert len(ids) == len(set(ids))


def test_pares():
    for condicao in config.CONDICOES_PRINCIPAIS:
        pares = config.pares(condicao)
        usados = [spec["id"] for par in pares for spec in par]
        assert len(pares) == 10 and len(usados) == len(set(usados)) == 20  # pares disjuntos
    assert config.pares("C3") == config.pares("C1") == config.pares("C4")
    for largura in config.LARGURAS_P5:
        pares = config.pares("P5", largura=largura)
        assert len(pares) == 3 and all(a["largura"] == b["largura"] == largura for a, b in pares)


def test_alphas():
    assert len(config.ALPHAS) == 21 and config.ALPHAS[0] == 0.0 and config.ALPHAS[-1] == 1.0
    assert config.ALPHA_MEDIO in config.ALPHAS


# --- utils -----------------------------------------------------------------
def test_checkpoint_ida_e_volta():
    sd = criar_mlp(16, 0).state_dict()
    salvar_checkpoint("sintetico-C1-m00", sd, {"semente": np.int64(3), "historico": {"perda": [np.float32(1.5)]}})
    assert checkpoint_existe("sintetico-C1-m00")
    sd2, metadados = carregar_checkpoint("sintetico-C1-m00")
    assert all(torch.equal(sd[k], sd2[k]) for k in sd)
    assert metadados["semente"] == 3 and metadados["historico"]["perda"] == [1.5]


def test_tabela_valida_colunas():
    with pytest.raises(ValueError):
        salvar_tabela(pd.DataFrame({"x": [1]}), "comite", "sintetico")
    linha = {coluna: 0 for coluna in config.COLUNAS["comite"]}
    salvar_tabela(pd.DataFrame([{**linha, "extra": 1}]), "comite", "sintetico")
    assert list(ler_tabelas("comite", "sintetico").columns) == config.COLUNAS["comite"]

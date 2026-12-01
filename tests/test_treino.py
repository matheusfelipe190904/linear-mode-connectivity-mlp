"""Contrato da F2 (src/treino.py)."""

import dataclasses

import pytest
import torch

from src import config, treino
from src.config import TREINO
from src.treino import treinar_modelo
from src.utils import checkpoint_existe, ler_tabelas

CFG_CURTA = dataclasses.replace(TREINO, epocas=3, tamanho_lote=50)


def spec(semente_init=1, semente_dados=2, largura=32):
    return {"id": "sintetico-C1-m00", "dataset": "sintetico", "condicao": "C1", "indice": 0,
            "largura": largura, "semente_init": semente_init, "semente_dados": semente_dados}


def iguais(sd1, sd2):
    return all(torch.equal(sd1[k], sd2[k]) for k in sd1)


def test_devolve_pesos_e_historico(dados_sinteticos):
    sd, historico = treinar_modelo(spec(), dados_sinteticos, CFG_CURTA)
    assert set(sd) == {f"camadas.{i}.{p}" for i in range(4) for p in ("weight", "bias")}
    assert sd["camadas.0.weight"].shape == (32, 784)
    assert all(tensor.device.type == "cpu" for tensor in sd.values())
    assert len(historico["perda_treino"]) == CFG_CURTA.epocas
    assert historico["tempo_s"] >= 0


def test_perda_de_treino_cai(dados_sinteticos):
    _, historico = treinar_modelo(spec(), dados_sinteticos, CFG_CURTA)
    assert historico["perda_treino"][-1] < historico["perda_treino"][0]


def test_reprodutivel(dados_sinteticos):
    sd1, _ = treinar_modelo(spec(), dados_sinteticos, CFG_CURTA)
    sd2, _ = treinar_modelo(spec(), dados_sinteticos, CFG_CURTA)
    assert iguais(sd1, sd2)


def test_nao_usa_o_gerador_global(dados_sinteticos):
    # Se o treino sorteasse algo com o gerador global (ex.: DataLoader com shuffle=True),
    # mudar torch.manual_seed mudaria o resultado.
    torch.manual_seed(0)
    sd1, _ = treinar_modelo(spec(), dados_sinteticos, CFG_CURTA)
    torch.manual_seed(999)
    sd2, _ = treinar_modelo(spec(), dados_sinteticos, CFG_CURTA)
    assert iguais(sd1, sd2)


def test_semente_dados_muda_o_resultado(dados_sinteticos):
    # Mesma inicialização (como em C2) e ordens diferentes: pesos finais diferentes.
    sd1, _ = treinar_modelo(spec(semente_dados=2), dados_sinteticos, CFG_CURTA)
    sd2, _ = treinar_modelo(spec(semente_dados=3), dados_sinteticos, CFG_CURTA)
    assert not torch.equal(sd1["camadas.0.weight"], sd2["camadas.0.weight"])


def test_nao_precisa_do_teste(dados_sinteticos):
    sem_teste = {k: v for k, v in dados_sinteticos.items() if not k.endswith("_teste")}
    treinar_modelo(spec(), sem_teste, CFG_CURTA)


# --- treinar_condicao ------------------------------------------------------
def test_treinar_condicao_salva_tudo_e_retoma(dados_sinteticos, monkeypatch):
    dados = {**dados_sinteticos, "dataset": config.DATASET_PRINCIPAL}
    tabela = treino.treinar_condicao("C1", dados, CFG_CURTA)
    assert list(tabela["id"]) == [s["id"] for s in config.especificacoes("C1")]
    assert set(config.COLUNAS["modelos"]) <= set(tabela.columns)
    assert all(checkpoint_existe(id_modelo) for id_modelo in tabela["id"])
    assert len(ler_tabelas("modelos", config.DATASET_PRINCIPAL)) == len(tabela)

    # Rodar de novo (como depois de a sessão do Colab cair) só lê os checkpoints.
    def nao_pode_treinar(*args, **kwargs):
        raise AssertionError("treinou de novo um modelo que já tinha checkpoint")

    monkeypatch.setattr(treino, "treinar_modelo", nao_pode_treinar)
    de_novo = treino.treinar_condicao("C1", dados, CFG_CURTA)
    assert de_novo["acuracia_teste"].tolist() == tabela["acuracia_teste"].tolist()


def test_recusa_checkpoint_de_outra_config(dados_sinteticos):
    # Um checkpoint de teste rápido na pasta compartilhada não pode virar modelo do experimento.
    dados = {**dados_sinteticos, "dataset": config.DATASET_PRINCIPAL}
    treino.treinar_condicao("C2", dados, CFG_CURTA)
    with pytest.raises(ValueError, match="pré-registro"):
        treino.treinar_condicao("C2", dados, dataclasses.replace(CFG_CURTA, epocas=4))

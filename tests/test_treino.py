"""Contrato da F2 (src/treino.py). Fica PENDENTE até as funções serem implementadas."""

import dataclasses

import torch

from src.config import TREINO
from src.treino import treinar_modelo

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

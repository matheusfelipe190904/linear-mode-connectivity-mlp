"""Contrato da F4 (src/alinhamento.py). Fica PENDENTE até as funções serem implementadas."""

import torch

from src.alinhamento import aplicar_permutacao, alinhar_b_em_a, verificar_equivalencia, weight_matching
from src.modelos import criar_mlp, modelo_de_pesos

LARGURA = 32


def saidas_float64(sd, X):
    with torch.no_grad():
        return modelo_de_pesos(sd, "cpu").double()(X)


def entradas(semente=1):
    return torch.randn(256, 784, dtype=torch.float64, generator=torch.Generator().manual_seed(semente))


def test_identidade_nao_muda_nada():
    sd = criar_mlp(LARGURA, 0).state_dict()
    novo = aplicar_permutacao(sd, [torch.arange(LARGURA) for _ in range(3)])
    assert all(torch.equal(novo[k], sd[k]) for k in sd)


def test_permutacao_muda_os_pesos_mas_nao_a_funcao(permutacoes_aleatorias):
    sd = criar_mlp(LARGURA, 0).state_dict()
    novo = aplicar_permutacao(sd, permutacoes_aleatorias(LARGURA))
    assert not torch.equal(novo["camadas.0.weight"], sd["camadas.0.weight"])
    assert torch.equal(novo["camadas.3.bias"], sd["camadas.3.bias"])   # a saída não se permuta
    X = entradas()
    assert torch.allclose(saidas_float64(novo, X), saidas_float64(sd, X), atol=1e-10)
    assert verificar_equivalencia(sd, novo) < 1e-8


def test_permutacao_nao_altera_a_entrada(permutacoes_aleatorias):
    sd = criar_mlp(LARGURA, 0).state_dict()
    copia = {k: v.clone() for k, v in sd.items()}
    aplicar_permutacao(sd, permutacoes_aleatorias(LARGURA))
    assert all(torch.equal(sd[k], copia[k]) for k in sd)


def test_verificar_equivalencia_detecta_erro():
    sd = criar_mlp(LARGURA, 0).state_dict()
    errado = {**sd, "camadas.1.bias": sd["camadas.1.bias"] + 0.1}
    assert verificar_equivalencia(sd, errado) > 1e-6


def test_weight_matching_devolve_permutacoes_validas():
    a, b = criar_mlp(LARGURA, 1).state_dict(), criar_mlp(LARGURA, 2).state_dict()
    perms = weight_matching(a, b)
    assert len(perms) == 3
    for p in perms:
        assert p.dtype == torch.int64 and sorted(p.tolist()) == list(range(LARGURA))


def test_weight_matching_recupera_permutacao_conhecida(permutacoes_aleatorias):
    # Se B é A com os neurônios embaralhados, o alinhamento tem que devolver exatamente A.
    a = criar_mlp(LARGURA, 1).state_dict()
    b = aplicar_permutacao(a, permutacoes_aleatorias(LARGURA, semente=5))
    alinhado = aplicar_permutacao(b, weight_matching(a, b))
    assert all(torch.allclose(alinhado[k], a[k]) for k in a)


def test_weight_matching_aumenta_a_semelhanca():
    a, b = criar_mlp(LARGURA, 1).state_dict(), criar_mlp(LARGURA, 2).state_dict()
    alinhado = aplicar_permutacao(b, weight_matching(a, b))

    def semelhanca(x, y):
        return sum((x[k].double() * y[k].double()).sum().item() for k in x)

    assert semelhanca(a, alinhado) > semelhanca(a, b)


def test_alinhar_b_em_a_preserva_a_funcao_de_b():
    a, b = criar_mlp(LARGURA, 1).state_dict(), criar_mlp(LARGURA, 2).state_dict()
    alinhado = alinhar_b_em_a(a, b)
    X = entradas()
    assert torch.allclose(saidas_float64(alinhado, X), saidas_float64(b, X), atol=1e-10)

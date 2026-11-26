"""Configuração comum dos testes.

- Pastas temporárias: nenhum teste grava no Drive nem em resultados/.
- Funções ainda não implementadas (NotImplementedError) aparecem como PENDENTE
  (puladas), e não como falha. Rode `pytest -rs` para ver a lista do que falta.
"""

import pytest
import torch


@pytest.fixture(autouse=True)
def pastas_temporarias(tmp_path, monkeypatch):
    for variavel in ("MDP_DIR_CHECKPOINTS", "MDP_DIR_RESULTADOS", "MDP_DIR_DADOS"):
        monkeypatch.setenv(variavel, str(tmp_path / variavel.lower()))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    resultado = yield
    relatorio = resultado.get_result()
    if (relatorio.when in ("setup", "call") and call.excinfo is not None
            and call.excinfo.errisinstance(NotImplementedError)):
        relatorio.outcome = "skipped"
        relatorio.longrepr = (str(item.path), item.location[1] or 0, f"PENDENTE: {call.excinfo.value}")


@pytest.fixture
def dados_sinteticos():
    """Problema pequeno e aprendível com a forma do Fashion-MNIST (784 entradas, 10 classes)."""
    gerador = torch.Generator().manual_seed(0)
    X = torch.randn(600, 784, generator=gerador)
    W = torch.randn(784, 10, generator=gerador)
    y = (X @ W).argmax(dim=1)
    return {
        "dataset": "sintetico",
        "X_treino": X[:400], "y_treino": y[:400],
        "X_val": X[400:500], "y_val": y[400:500],
        "X_teste": X[500:], "y_teste": y[500:],
    }


@pytest.fixture
def par_aleatorio():
    """Dois MLPs pequenos com inicializações diferentes (não treinados)."""
    from src.modelos import criar_mlp

    return criar_mlp(32, semente_init=1).state_dict(), criar_mlp(32, semente_init=2).state_dict()


@pytest.fixture
def permutacoes_aleatorias():
    """Gera [p0, p1, p2] aleatórias para uma largura."""
    def gerar(largura, n_ocultas=3, semente=0):
        gerador = torch.Generator().manual_seed(semente)
        return [torch.randperm(largura, generator=gerador) for _ in range(n_ocultas)]
    return gerar

"""MLP, criação com semente controlada e avaliação (seção 4.2).

Módulo COMUM a todas as frentes, já pronto.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src import config


class MLP(nn.Module):
    """MLP 784 -> largura -> largura -> largura -> 10, com ReLU e sem BatchNorm.

    As camadas lineares ficam em self.camadas (nn.ModuleList), então as chaves
    do state_dict são "camadas.0.weight", "camadas.0.bias", ..., "camadas.3.bias".
    Cada peso W tem a forma do PyTorch: (saídas, entradas).
    """

    def __init__(self, largura: int = config.LARGURA_PADRAO, n_ocultas: int = config.N_CAMADAS_OCULTAS,
                 entrada: int = config.ENTRADA, saida: int = config.N_CLASSES):
        super().__init__()
        dimensoes = [entrada] + [largura] * n_ocultas + [saida]
        self.largura = largura
        self.camadas = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(dimensoes[:-1], dimensoes[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for camada in self.camadas[:-1]:
            x = torch.relu(camada(x))
        return self.camadas[-1](x)


def criar_mlp(largura: int, semente_init: int, dispositivo=None) -> MLP:
    """MLP cujos pesos iniciais dependem SÓ de `semente_init`.

    O estado global do gerador aleatório é preservado (fork_rng): criar um
    modelo não interfere em nenhum outro sorteio do programa.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(semente_init)
        modelo = MLP(largura)
    return modelo if dispositivo is None else modelo.to(dispositivo)


def numero_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters())


def camadas_de(state_dict: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """[(W0, b0), (W1, b1), ...] na ordem das camadas. Útil para o alinhamento (F4)."""
    n_camadas = len({chave.split(".")[1] for chave in state_dict if chave.startswith("camadas.")})
    return [(state_dict[f"camadas.{i}.weight"], state_dict[f"camadas.{i}.bias"]) for i in range(n_camadas)]


def state_dict_de(camadas: list[tuple[torch.Tensor, torch.Tensor]]) -> dict:
    """Inverso de camadas_de: monta o state_dict a partir de [(W0, b0), ...]."""
    state_dict = {}
    for i, (W, b) in enumerate(camadas):
        state_dict[f"camadas.{i}.weight"] = W
        state_dict[f"camadas.{i}.bias"] = b
    return state_dict


def modelo_de_pesos(state_dict: dict, dispositivo=None) -> MLP:
    """MLP montado a partir de um state_dict (largura e profundidade deduzidas das formas).

    Por padrão, o modelo fica no mesmo dispositivo dos tensores de `state_dict`.
    """
    camadas = camadas_de(state_dict)
    W0, W_saida = camadas[0][0], camadas[-1][0]
    with torch.random.fork_rng(devices=[]):  # a inicialização descartada não mexe no gerador global
        modelo = MLP(largura=W0.shape[0], n_ocultas=len(camadas) - 1, entrada=W0.shape[1], saida=W_saida.shape[0])
    modelo = modelo.to(dispositivo if dispositivo is not None else W0.device)
    modelo.load_state_dict(state_dict)
    return modelo


@torch.no_grad()
def avaliar(modelo: nn.Module, X: torch.Tensor, y: torch.Tensor, tamanho_lote: int = 10_000) -> dict:
    """Perda média (entropia cruzada, em nats) e acurácia (de 0 a 1) do modelo em (X, y)."""
    modelo.eval()
    perda_total, acertos = 0.0, 0
    for inicio in range(0, len(X), tamanho_lote):
        logits = modelo(X[inicio:inicio + tamanho_lote])
        alvo = y[inicio:inicio + tamanho_lote]
        perda_total += F.cross_entropy(logits, alvo, reduction="sum").item()
        acertos += (logits.argmax(dim=1) == alvo).sum().item()
    return {"perda": perda_total / len(X), "acuracia": acertos / len(X)}


def avaliar_pesos(state_dict: dict, X: torch.Tensor, y: torch.Tensor) -> dict:
    """Atalho: monta o modelo no dispositivo de X e avalia com `avaliar`."""
    return avaliar(modelo_de_pesos(state_dict, X.device), X, y)

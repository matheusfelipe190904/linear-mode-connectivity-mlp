"""Carregamento dos dados (seção 4.1).

Módulo COMUM a todas as frentes, já pronto. Os conjuntos inteiros ficam na
memória do dispositivo como tensores (o Fashion-MNIST ocupa cerca de 220 MB em
float32), o que dispensa o DataLoader e deixa o treino bem mais rápido.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

from src import config
from src.utils import escolher_dispositivo


def carregar_dados(dataset: str = config.DATASET_PRINCIPAL, dispositivo=None) -> dict:
    """Baixa (se preciso) e prepara um conjunto de dados.

    Devolve um dicionário com
      X_treino, y_treino   55 mil imagens (treino menos a validação)
      X_val, y_val         5 mil imagens, só para o piloto
      X_teste, y_teste     10 mil imagens
      dataset, media, desvio
    Os X são float32 com 784 colunas (imagem achatada) e normalizados com a média
    e o desvio do treino; os y são int64. Tudo já no `dispositivo`.
    """
    from torchvision import datasets  # importado aqui: os testes não precisam do torchvision

    classes = {"fashion_mnist": datasets.FashionMNIST, "mnist": datasets.MNIST}
    if dataset not in classes:
        raise ValueError(f"dataset deve ser um de {list(classes)}, não {dataset!r}")
    raiz = config.dir_dados()
    treino = classes[dataset](raiz, train=True, download=True)
    teste = classes[dataset](raiz, train=False, download=True)
    dados = preparar_tensores(treino.data, treino.targets, teste.data, teste.targets, dispositivo=dispositivo)
    dados["dataset"] = dataset
    return dados


def preparar_tensores(imagens_treino: torch.Tensor, rotulos_treino: torch.Tensor,
                      imagens_teste: torch.Tensor, rotulos_teste: torch.Tensor,
                      n_validacao: int = config.N_VALIDACAO, semente: int = config.SEMENTE_DIVISAO,
                      dispositivo=None) -> dict:
    """Separa a validação, achata as imagens (uint8, N x 28 x 28) e normaliza.

    A média e o desvio vêm só da parte de treino; validação e teste usam os mesmos valores.
    """
    dispositivo = escolher_dispositivo(dispositivo)
    gerador = torch.Generator().manual_seed(semente)
    ordem = torch.randperm(len(imagens_treino), generator=gerador)
    idx_val, idx_treino = ordem[:n_validacao], ordem[n_validacao:]

    def achatar(imagens: torch.Tensor) -> torch.Tensor:
        return imagens.reshape(len(imagens), -1).float() / 255.0

    X_treino = achatar(imagens_treino[idx_treino])
    media, desvio = X_treino.mean().item(), X_treino.std().item()

    def normalizar(X: torch.Tensor) -> torch.Tensor:
        return ((X - media) / desvio).to(dispositivo)

    return {
        "X_treino": normalizar(X_treino),
        "y_treino": rotulos_treino[idx_treino].long().to(dispositivo),
        "X_val": normalizar(achatar(imagens_treino[idx_val])),
        "y_val": rotulos_treino[idx_val].long().to(dispositivo),
        "X_teste": normalizar(achatar(imagens_teste)),
        "y_teste": rotulos_teste.long().to(dispositivo),
        "media": media,
        "desvio": desvio,
    }


def subconjunto_treino(dados: dict, n: int = config.N_TREINO_AVALIACAO,
                       semente: int = config.SEMENTE_SUBCONJUNTO) -> tuple[torch.Tensor, torch.Tensor]:
    """Amostra fixa do treino, usada para medir perda e barreira no conjunto de treino."""
    gerador = torch.Generator().manual_seed(semente)
    idx = torch.randperm(len(dados["X_treino"]), generator=gerador)[:n].to(dados["X_treino"].device)
    return dados["X_treino"][idx], dados["y_treino"][idx]


def conjuntos_avaliacao(dados: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Os conjuntos em que curvas e barreiras são medidas: {"teste": (X, y), "treino": (X, y)}."""
    return {"teste": (dados["X_teste"], dados["y_teste"]), "treino": subconjunto_treino(dados)}


def iterar_lotes(X: torch.Tensor, y: torch.Tensor, tamanho_lote: int,
                 gerador: torch.Generator) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Percorre (X, y) em minilotes embaralhados, numa ordem definida só por `gerador`.

    O gerador é a "semente da ordem dos dados" (seção 4.3). Crie um por modelo,
    com torch.Generator().manual_seed(spec["semente_dados"]), e reutilize-o em
    todas as épocas: cada época sai com uma ordem diferente, mas a sequência toda
    é reproduzível. O último lote pode ser menor.
    """
    ordem = torch.randperm(len(X), generator=gerador).to(X.device)
    for inicio in range(0, len(X), tamanho_lote):
        idx = ordem[inicio:inicio + tamanho_lote]
        yield X[idx], y[idx]

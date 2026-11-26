"""Utilidades comuns: dispositivo, determinismo, checkpoints, tabelas e figuras.

Módulo COMUM a todas as frentes, já pronto.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import torch

from src import config


# ---------------------------------------------------------------------------
# Dispositivo e determinismo
# ---------------------------------------------------------------------------
def escolher_dispositivo(preferido: str | torch.device | None = None) -> torch.device:
    """GPU se houver, senão CPU. `preferido` força um dispositivo ("cpu", "cuda")."""
    if preferido is not None:
        return torch.device(preferido)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configurar_determinismo() -> None:
    """Pede ao PyTorch algoritmos determinísticos sempre que existirem.

    Chame antes da primeira operação na GPU. Alguns kernels de GPU não têm versão
    determinística; com warn_only=True o PyTorch só avisa. Diferenças minúsculas
    entre execuções na GPU são esperadas e não mudam as conclusões, porque a
    incerteza do estudo vem da variação entre pares de modelos.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def caminho_checkpoint(id_modelo: str) -> Path:
    return config.dir_checkpoints() / f"{id_modelo}.pt"


def checkpoint_existe(id_modelo: str) -> bool:
    return caminho_checkpoint(id_modelo).exists()


def _para_python(valor):
    """Converte escalares do NumPy/PyTorch e caminhos em tipos nativos do Python,
    para que torch.load(weights_only=True) aceite os metadados."""
    if isinstance(valor, dict):
        return {str(chave): _para_python(v) for chave, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_para_python(v) for v in valor]
    if isinstance(valor, Path):
        return str(valor)
    if hasattr(valor, "item") and getattr(valor, "ndim", None) == 0:
        return valor.item()
    return valor


def salvar_checkpoint(id_modelo: str, state_dict: dict, metadados: dict | None = None) -> Path:
    """Salva pesos (na CPU) e metadados em <dir_checkpoints>/<id_modelo>.pt.

    A gravação é atômica (arquivo temporário + renomeação): se a sessão cair no
    meio, não sobra um checkpoint pela metade que pareça válido.
    """
    caminho = caminho_checkpoint(id_modelo)
    temporario = caminho.with_name(caminho.name + ".tmp")
    pesos = {chave: tensor.detach().cpu().clone() for chave, tensor in state_dict.items()}
    torch.save({"state_dict": pesos, "metadados": _para_python(metadados or {})}, temporario)
    os.replace(temporario, caminho)
    return caminho


def carregar_checkpoint(id_modelo: str, dispositivo: str | torch.device = "cpu") -> tuple[dict, dict]:
    """Devolve (state_dict, metadados) de um modelo salvo com salvar_checkpoint."""
    caminho = caminho_checkpoint(id_modelo)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Checkpoint não encontrado: {caminho}. A F2 já treinou este modelo? "
            "A pasta está certa (variável MDP_DIR_CHECKPOINTS, definida na 1ª célula dos notebooks)?"
        )
    pacote = torch.load(caminho, map_location=dispositivo, weights_only=True)
    return pacote["state_dict"], pacote["metadados"]


# ---------------------------------------------------------------------------
# Tabelas (formato em config.COLUNAS)
# ---------------------------------------------------------------------------
def nome_tabela(tipo: str, dataset: str, condicao: str | None = None) -> str:
    """Ex.: nome_tabela("barreiras", "fashion_mnist", "C1") -> "barreiras_fashion_mnist_C1.csv"."""
    if tipo not in config.COLUNAS:
        raise ValueError(f"tipo de tabela deve ser um de {list(config.COLUNAS)}, não {tipo!r}")
    sufixo = f"_{condicao}" if condicao else ""
    return f"{tipo}_{dataset}{sufixo}.csv"


def salvar_tabela(df: pd.DataFrame, tipo: str, dataset: str, condicao: str | None = None) -> Path:
    """Valida as colunas do contrato (config.COLUNAS[tipo]) e grava o CSV.

    Colunas extras são descartadas; colunas faltando geram erro na hora, e não
    só quando a F5 for ler a tabela.
    """
    caminho = config.dir_tabelas() / nome_tabela(tipo, dataset, condicao)  # valida o tipo
    colunas = config.COLUNAS[tipo]
    faltando = [coluna for coluna in colunas if coluna not in df.columns]
    if faltando:
        raise ValueError(f"Tabela '{tipo}' sem as colunas {faltando}. Formato esperado (config.COLUNAS): {colunas}")
    df[colunas].to_csv(caminho, index=False)
    return caminho


def ler_tabelas(tipo: str, dataset: str | None = None) -> pd.DataFrame:
    """Junta todas as tabelas de um tipo (de todas as condições) em um só DataFrame."""
    nome_tabela(tipo, dataset or "x")  # valida o tipo
    padrao = f"{tipo}_{dataset}*.csv" if dataset else f"{tipo}_*.csv"
    arquivos = sorted(config.dir_tabelas().glob(padrao))
    if not arquivos:
        raise FileNotFoundError(f"Nenhuma tabela '{padrao}' em {config.dir_tabelas()}.")
    return pd.concat([pd.read_csv(arquivo) for arquivo in arquivos], ignore_index=True)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def salvar_figura(figura, nome: str) -> Path:
    """Salva a figura em PNG (200 dpi) e PDF em dir_figuras(); devolve o caminho do PNG."""
    caminho = config.dir_figuras() / f"{nome}.png"
    figura.savefig(caminho, dpi=200, bbox_inches="tight")
    figura.savefig(caminho.with_suffix(".pdf"), bbox_inches="tight")
    return caminho

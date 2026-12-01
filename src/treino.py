"""F2 · Treinamento (responsável: Matheus Felipe).

O que esta frente entrega
  1. treinar_modelo: treina UM MLP a partir de uma especificação (sementes e largura).
  2. treinar_condicao: treina todos os modelos de C1, C2 ou P5, salva um checkpoint
     por modelo e a tabela modelos_<dataset>_<condicao>.csv (Tabela 1, seção 5).

A ideia central desta frente é separar as duas fontes de aleatoriedade do treino:
  semente_init   decide só os pesos iniciais (modelos.criar_mlp)
  semente_dados  decide só a ordem dos minilotes (um torch.Generator próprio)
É essa separação que permite à C2 (mesma inicialização, ordem diferente) isolar o
efeito da ordem dos dados.

Contrato verificado por tests/test_treino.py:  pytest tests/test_treino.py -rs
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import pandas as pd
import torch
import torch.nn.functional as F

from src import config
from src.config import TREINO, ConfigTreino
from src.dados import carregar_dados, conjuntos_avaliacao, iterar_lotes
from src.modelos import avaliar, avaliar_pesos, criar_mlp
from src.utils import (
    carregar_checkpoint,
    checkpoint_existe,
    configurar_determinismo,
    escolher_dispositivo,
    salvar_checkpoint,
    salvar_tabela,
)


def criar_otimizador(parametros, cfg: ConfigTreino) -> torch.optim.Optimizer:
    """Otimizador do pré-registro para `parametros` (também usado no treino da curva de Bézier)."""
    parametros = list(parametros)
    if cfg.otimizador == "adam":
        return torch.optim.Adam(parametros, lr=cfg.taxa_aprendizado, weight_decay=cfg.decaimento_pesos)
    if cfg.otimizador == "sgd":
        return torch.optim.SGD(parametros, lr=cfg.taxa_aprendizado, momentum=cfg.momento,
                               weight_decay=cfg.decaimento_pesos)
    raise ValueError(f'otimizador deve ser "adam" ou "sgd", não {cfg.otimizador!r}')


def treinar_modelo(spec: dict, dados: dict, cfg: ConfigTreino = TREINO, dispositivo=None,
                   verbose: bool = False) -> tuple[dict, dict]:
    """Treina um MLP conforme `spec` e devolve (state_dict, historico).

    Parâmetros
      spec         item de config.especificacoes(...): usa "largura", "semente_init" e "semente_dados".
      dados        saída de dados.carregar_dados(...). Usa X_treino e y_treino; X_val e y_val, se
                   existirem, só para acompanhar o treino.
      cfg          hiperparâmetros (config.TREINO). Os testes passam uma versão curta.
      dispositivo  onde treinar; padrão = dispositivo de dados["X_treino"].
      verbose      se True, imprime a perda (e a acurácia de validação) a cada época.

    Retorno
      state_dict   pesos finais, com os tensores na CPU (prontos para utils.salvar_checkpoint).
      historico    "perda_treino" (lista, uma perda média por época), "tempo_s" e, se houver
                   validação, "acuracia_val" (lista por época).

    O teste nunca é usado aqui, e nada do treino sorteia com o gerador global: a única
    aleatoriedade depois da inicialização é a ordem dos lotes, controlada por `gerador`.
    """
    configurar_determinismo()
    dispositivo = torch.device(dispositivo) if dispositivo is not None else dados["X_treino"].device
    X, y = dados["X_treino"].to(dispositivo), dados["y_treino"].to(dispositivo)
    tem_validacao = "X_val" in dados and "y_val" in dados
    if tem_validacao:
        X_val, y_val = dados["X_val"].to(dispositivo), dados["y_val"].to(dispositivo)

    # 1. Pesos iniciais: dependem só de semente_init (em C2, todos os modelos usam a mesma).
    modelo = criar_mlp(spec["largura"], spec["semente_init"], dispositivo)
    # 2. Ordem dos lotes: um gerador por modelo, criado uma vez e reutilizado em todas as épocas.
    gerador = torch.Generator().manual_seed(spec["semente_dados"])
    # 3. Otimizador (Adam, pelo pré-registro).
    otimizador = criar_otimizador(modelo.parameters(), cfg)

    historico = {"perda_treino": []}
    if tem_validacao:
        historico["acuracia_val"] = []

    inicio = time.perf_counter()
    for epoca in range(1, cfg.epocas + 1):
        modelo.train()
        # A soma fica no dispositivo: chamar .item() a cada lote forçaria uma sincronização por passo.
        soma_perdas = torch.zeros((), device=dispositivo)
        for xb, yb in iterar_lotes(X, y, cfg.tamanho_lote, gerador):
            perda = F.cross_entropy(modelo(xb), yb)
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            otimizador.step()
            soma_perdas += perda.detach() * len(yb)   # média ponderada: o último lote é menor
        historico["perda_treino"].append(soma_perdas.item() / len(X))

        linha = f"época {epoca:2d}/{cfg.epocas} | perda de treino {historico['perda_treino'][-1]:.4f}"
        if tem_validacao:
            historico["acuracia_val"].append(avaliar(modelo, X_val, y_val)["acuracia"])
            linha += f" | acurácia de validação {historico['acuracia_val'][-1]:.4f}"
        if verbose:
            print(linha)
    historico["tempo_s"] = time.perf_counter() - inicio

    state_dict = {chave: tensor.detach().cpu() for chave, tensor in modelo.state_dict().items()}
    return state_dict, historico


def _conferir_checkpoint(spec: dict, metadados: dict, config_atual: dict) -> None:
    """Garante que um checkpoint reaproveitado tem as mesmas sementes e hiperparâmetros.

    A pasta do Drive é compartilhada: um teste rápido (com poucas épocas, por exemplo)
    gravado ali não pode ser confundido com um modelo do experimento.
    """
    divergencias = [campo for campo in ("largura", "semente_init", "semente_dados")
                    if metadados.get(campo) != spec[campo]]
    if metadados.get("config") != config_atual:
        divergencias.append("config de treino")
    if divergencias:
        raise ValueError(
            f"O checkpoint {spec['id']} não bate com o pré-registro ({', '.join(divergencias)}). "
            "Apague esse arquivo da pasta de checkpoints ou rode com sobrescrever=True."
        )


def treinar_condicao(condicao: str, dados: dict, cfg: ConfigTreino = TREINO, dispositivo=None,
                     sobrescrever: bool = False) -> pd.DataFrame:
    """Treina todos os modelos de uma condição ("C1", "C2" ou "P5") e gera a Tabela 1.

    É RETOMÁVEL: se a sessão do Colab cair, rodar de novo pula os modelos cujo checkpoint
    já existe (a menos que sobrescrever=True). Cada checkpoint é salvo logo depois do treino
    do seu modelo. Checkpoints com outras sementes ou outra config são recusados.

    Para cada modelo, avalia nos conjuntos de teste e de treino (amostra fixa de 10 mil
    imagens) e devolve/salva uma linha com as colunas de config.COLUNAS["modelos"].
    """
    dispositivo = torch.device(dispositivo) if dispositivo is not None else dados["X_treino"].device
    especificacoes = config.especificacoes(condicao, dados["dataset"])
    conjuntos = conjuntos_avaliacao(dados)
    config_atual = dataclasses.asdict(cfg)

    linhas = []
    for numero, spec in enumerate(especificacoes, start=1):
        if checkpoint_existe(spec["id"]) and not sobrescrever:
            state_dict, metadados = carregar_checkpoint(spec["id"], dispositivo)
            _conferir_checkpoint(spec, metadados, config_atual)
            tempo, origem = metadados["historico"]["tempo_s"], "do checkpoint"
        else:
            state_dict, historico = treinar_modelo(spec, dados, cfg, dispositivo)
            salvar_checkpoint(spec["id"], state_dict, {**spec, "historico": historico, "config": config_atual})
            tempo, origem = historico["tempo_s"], "treinado agora"

        teste = avaliar_pesos(state_dict, *conjuntos["teste"])
        treino = avaliar_pesos(state_dict, *conjuntos["treino"])
        linhas.append({
            **spec,
            "perda_teste": teste["perda"], "acuracia_teste": teste["acuracia"],
            "perda_treino": treino["perda"], "acuracia_treino": treino["acuracia"],
            "tempo_s": tempo,
        })
        print(f"[{numero:2d}/{len(especificacoes)}] {spec['id']}: acurácia de teste {teste['acuracia']:.4f} "
              f"| {tempo:5.1f} s ({origem})")

    tabela = pd.DataFrame(linhas)
    caminho = salvar_tabela(tabela, "modelos", dados["dataset"], condicao)
    print(f"Tabela salva em {caminho}")
    return tabela


def main() -> None:
    """Linha de comando, para treinar fora do notebook (localmente ou em um cluster).

    Exemplo:  python -m src.treino --condicao C1 C2 --dataset fashion_mnist
    """
    parser = argparse.ArgumentParser(description="Treina os modelos de uma ou mais condições.")
    parser.add_argument("--condicao", nargs="+", default=["C1", "C2"], choices=list(config.CONDICOES_TREINADAS))
    parser.add_argument("--dataset", default=config.DATASET_PRINCIPAL, choices=list(config.DATASETS))
    parser.add_argument("--dispositivo", default=None, help='"cpu" ou "cuda"; padrão: GPU se houver')
    parser.add_argument("--sobrescrever", action="store_true", help="treina de novo mesmo com checkpoint")
    args = parser.parse_args()

    dispositivo = escolher_dispositivo(args.dispositivo)
    dados = carregar_dados(args.dataset, dispositivo)
    for condicao in args.condicao:
        tabela = treinar_condicao(condicao, dados, dispositivo=dispositivo, sobrescrever=args.sobrescrever)
        print(tabela[["id", "acuracia_teste", "tempo_s"]].to_string(index=False))


if __name__ == "__main__":
    main()

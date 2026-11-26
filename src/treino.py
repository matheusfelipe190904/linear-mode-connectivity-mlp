"""F2 · Treinamento — ESQUELETO, a preencher pelo responsável da frente.

O que esta frente entrega
  1. treinar_modelo: treina UM MLP a partir de uma especificação (sementes e largura).
  2. treinar_condicao: treina todos os modelos de C1, C2 ou P5, salva um checkpoint
     por modelo e a tabela modelos_<dataset>_<condicao>.csv (Tabela 1, seção 5).

Já está pronto para usar
  config.especificacoes(condicao, dataset)   lista de modelos, com as sementes
  modelos.criar_mlp(largura, semente_init)    inicialização controlada pela semente
  dados.iterar_lotes(X, y, lote, gerador)     ordem dos lotes controlada pelo gerador
  modelos.avaliar / modelos.avaliar_pesos     perda e acurácia
  utils.salvar_checkpoint, checkpoint_existe, carregar_checkpoint, salvar_tabela

Contrato verificado por tests/test_treino.py:  pytest tests/test_treino.py -rs
Não mudem as assinaturas: o notebook 01 e a linha de comando abaixo dependem delas.
"""

from __future__ import annotations

import argparse
import dataclasses  # noqa: F401  (útil para salvar a config nos metadados: dataclasses.asdict(cfg))
import time  # noqa: F401

import pandas as pd
import torch  # noqa: F401
import torch.nn.functional as F  # noqa: F401

from src import config
from src.config import TREINO, ConfigTreino
from src.dados import carregar_dados, conjuntos_avaliacao, iterar_lotes  # noqa: F401
from src.modelos import avaliar, avaliar_pesos, criar_mlp  # noqa: F401
from src.utils import (  # noqa: F401
    carregar_checkpoint,
    checkpoint_existe,
    escolher_dispositivo,
    salvar_checkpoint,
    salvar_tabela,
)


def treinar_modelo(spec: dict, dados: dict, cfg: ConfigTreino = TREINO, dispositivo=None,
                   verbose: bool = False) -> tuple[dict, dict]:
    """Treina um MLP conforme `spec` e devolve (state_dict, historico).

    Parâmetros
      spec         item de config.especificacoes(...): usa "largura", "semente_init" e "semente_dados".
      dados        saída de dados.carregar_dados(...). Usa X_treino e y_treino; X_val e y_val, se
                   existirem, só para acompanhar o treino.
      cfg          hiperparâmetros (config.TREINO). Os testes passam uma versão curta.
      dispositivo  onde treinar; padrão = dispositivo de dados["X_treino"].
      verbose      se True, imprime a perda a cada época.

    Retorno
      state_dict   pesos finais, com os tensores na CPU (prontos para utils.salvar_checkpoint).
      historico    dicionário com pelo menos
                     "perda_treino": lista com a perda média de cada época (len == cfg.epocas)
                     "tempo_s": duração do treino, em segundos
                   e, se houver validação, "acuracia_val": lista por época.

    Passo a passo sugerido
      1. modelo = criar_mlp(spec["largura"], spec["semente_init"], dispositivo)
         A inicialização depende só de semente_init (em C2, todos os modelos usam a mesma).
      2. gerador = torch.Generator().manual_seed(spec["semente_dados"])
         UM gerador por modelo, criado uma vez e reutilizado em todas as épocas.
      3. otimizador = torch.optim.Adam(modelo.parameters(), lr=cfg.taxa_aprendizado,
                                        weight_decay=cfg.decaimento_pesos)
         (se o grupo decidir por SGD: torch.optim.SGD(..., momentum=cfg.momento))
      4. Para cada uma das cfg.epocas:
           modelo.train()
           para xb, yb em iterar_lotes(X_treino, y_treino, cfg.tamanho_lote, gerador):
               perda = F.cross_entropy(modelo(xb), yb)
               otimizador.zero_grad(); perda.backward(); otimizador.step()
           guardar a perda média da época (média ponderada pelo tamanho de cada lote)
           (opcional) avaliar(modelo, X_val, y_val)["acuracia"]
      5. Devolver {k: v.detach().cpu() for k, v in modelo.state_dict().items()} e o histórico.

    Cuidados
      - Nunca usar X_teste/y_teste aqui: o teste não entra em nenhuma decisão.
      - Não chamar torch.manual_seed nem usar sorteios do gerador global (torch.randperm sem
        generator, DataLoader com shuffle=True). A única aleatoriedade do treino é a ordem dos
        lotes, controlada por `gerador`; é isso que permite à C2 isolar o efeito da ordem.
      - Treinar sempre as cfg.epocas completas, sem parada antecipada.
    """
    # TODO(F2): implementar seguindo o passo a passo acima.
    raise NotImplementedError("F2: implementar treinar_modelo (ver a docstring)")


def treinar_condicao(condicao: str, dados: dict, cfg: ConfigTreino = TREINO, dispositivo=None,
                     sobrescrever: bool = False) -> pd.DataFrame:
    """Treina todos os modelos de uma condição ("C1", "C2" ou "P5") e gera a Tabela 1.

    Precisa ser RETOMÁVEL: se a sessão do Colab cair, rodar de novo pula os modelos
    cujo checkpoint já existe (a menos que sobrescrever=True).

    Para cada spec em config.especificacoes(condicao, dados["dataset"]):
      1. Se checkpoint_existe(spec["id"]) e não sobrescrever: state_dict, metadados =
         carregar_checkpoint(spec["id"]) e pular o treino (o tempo vem dos metadados).
      2. Senão: state_dict, historico = treinar_modelo(spec, dados, cfg, dispositivo) e
         salvar_checkpoint(spec["id"], state_dict, {**spec, "historico": historico,
         "config": dataclasses.asdict(cfg)}) logo em seguida, antes do próximo modelo.
      3. Avaliar nos dois conjuntos de dados.conjuntos_avaliacao(dados): "teste" e "treino"
         (avaliar_pesos(state_dict, X, y), com X já no dispositivo).
      4. Montar uma linha com as colunas de config.COLUNAS["modelos"].

    Ao final: salvar_tabela(df, "modelos", dados["dataset"], condicao) e devolver df.
    Dica: imprimir id, acurácia de teste e tempo de cada modelo, para acompanhar no Colab.
    """
    # TODO(F2): implementar seguindo o passo a passo acima.
    raise NotImplementedError("F2: implementar treinar_condicao (ver a docstring)")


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

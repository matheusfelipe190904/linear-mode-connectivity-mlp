# Média de pesos entre redes treinadas com sementes diferentes

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matheusfelipe190904/linear-mode-connectivity-mlp/blob/main/notebooks/00_visao_geral.ipynb)

Trabalho final de **Aprendizado de Máquina Supervisionado** (INF0412) · UFG · 2026/2 · Prof. Lucas Araujo Pereira.
Formato: [Example Deep Learning Project](https://deeplearning.neuromatch.io/projects/modelingsteps/Example_Deep_Learning_Project.html), da Neuromatch.

> **Pergunta:** dois modelos treinados no mesmo conjunto de dados, com sementes diferentes, podem ser combinados pela média dos pesos sem perder desempenho?

Treinamos MLPs (784 → 512 → 512 → 512 → 10, ReLU) no Fashion-MNIST e medimos a perda de teste ao longo da reta entre os pesos de pares de modelos. O ponto do meio da reta é a média dos pesos.

| Condição | O que muda entre os dois modelos do par |
| --- | --- |
| C1 | Inicialização e ordem dos dados |
| C2 | Só a ordem dos dados (mesma inicialização) |
| C3 | Igual a C1, mas os neurônios de B são alinhados aos de A por permutação (*weight matching*) antes da média |
| C4 | Igual a C1, mas o caminho entre A e B é uma curva de Bézier treinada, e não a reta |

O modelo médio também é comparado ao comitê dos dois modelos (média das saídas). Uma varredura de largura (P5) mostra como a barreira muda com o tamanho das camadas ocultas, e o estudo é repetido no MNIST como verificação.

## Integrantes e frentes

| Frente | Responsável | Código | Notebook |
| --- | --- | --- | --- |
| F1 · Revisão e motivação | Yago Coqueiro | este README (Motivação) e slides | — |
| F2 · Treinamento e curva de Bézier (C4) | Matheus Felipe | `src/treino.py` e `src/curvas.py` | `01_treinamento.ipynb` e `05_curvas.ipynb` |
| F3 · Interpolação e comitê | André Guilherme | `src/interpolacao.py` | `02_interpolacao.ipynb` |
| F4 · Alinhamento | Ivo | `src/alinhamento.py` | `03_alinhamento.ipynb` |
| F5 · Análise e integração | Luccas José | `src/analise.py` | `04_analise.ipynb` e `00_visao_geral.ipynb` |

Os módulos comuns (`config`, `dados`, `modelos`, `utils`) já estão prontos. Os das frentes são esqueletos: cada função tem a docstring com o passo a passo e um teste que diz quando ela está pronta. Fluxo de trabalho e checklists em [CONTRIBUTING.md](CONTRIBUTING.md).

## Como rodar

**No Colab (recomendado):**

1. Abra o notebook da sua frente pelo botão "Abrir no Colab" no topo dele.
2. Em *Ambiente de execução → Alterar o tipo de ambiente de execução*, escolha **GPU T4**.
3. Rode a primeira célula. Ela clona o repositório, monta o Drive e aponta checkpoints e tabelas para a pasta compartilhada `media-de-pesos-mlp`, que precisa estar como atalho em "Meu Drive" (detalhes em [CONTRIBUTING.md](CONTRIBUTING.md#pasta-do-drive)).

**Localmente:**

```bash
git clone https://github.com/matheusfelipe190904/linear-mode-connectivity-mlp.git
cd linear-mode-connectivity-mlp
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows (PowerShell); no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -rs                       # estado das frentes
python -m src.treino --condicao C1 C2   # treina sem notebook (depois que a F2 implementar)
```

Localmente, checkpoints vão para `checkpoints/` (fora do Git) e tabelas para `resultados/`.

## Estado das frentes

```bash
pytest -rs
```

Os testes dos módulos comuns passam desde o início. Os de cada frente aparecem como **PENDENTE** até a função correspondente ser implementada e passam a valer como teste de verdade a partir daí. Uma frente está pronta quando o arquivo de testes dela passa inteiro.

## Estrutura

```text
linear-mode-connectivity-mlp/
├── src/
│   ├── config.py        comum (pronto): hiperparâmetros, sementes, pares, formato das tabelas
│   ├── dados.py         comum (pronto): Fashion-MNIST/MNIST na GPU, lotes com semente própria
│   ├── modelos.py       comum (pronto): MLP, criação com semente, avaliação
│   ├── utils.py         comum (pronto): dispositivo, checkpoints, tabelas e figuras
│   ├── treino.py        F2 (pronto)
│   ├── curvas.py        C4, curva de Bézier (pronto)
│   ├── interpolacao.py  F3 (esqueleto)
│   ├── alinhamento.py   F4 (esqueleto)
│   └── analise.py       F5 (esqueleto)
├── notebooks/           00 a 05: só chamam as funções de src/
├── tests/               contrato de cada frente (pytest)
├── resultados/          versões finais das tabelas e figuras (a F5 copia no fim)
├── scripts/             configurar_usuario.py
├── docs/                revisão bibliográfica (F1)
└── apresentacao/        slides de cada frente no padrão INF/UFG (f1-motivacao/)
```

## Contrato entre as frentes

**Pré-registro.** Hiperparâmetros, sementes, pares, grade de α e critérios ficam em `src/config.py`. Mudanças só com acordo do grupo.

**Checkpoints.** Um arquivo `<pasta>/checkpoints/<id>.pt` por modelo, com ids como `fashion_mnist-C1-m00` (lista completa em `config.especificacoes`). Gravar e ler sempre com `utils.salvar_checkpoint` e `utils.carregar_checkpoint`.

**Tabelas.** Em `<pasta>/resultados/tabelas/`, com as colunas fixas de `config.COLUNAS`. `utils.salvar_tabela` recusa uma tabela com colunas faltando.

| Arquivo | Quem gera | Uma linha por |
| --- | --- | --- |
| `modelos_<dataset>_<C1, C2 ou P5>.csv` | F2 | modelo |
| `curvas_<dataset>_<C1, C2, C3, C4 ou P5>.csv` | F3 (C1, C2), F4 (C3, P5) e F2 (C4) | par × conjunto × α |
| `barreiras_<dataset>_<C1, C2, C3, C4 ou P5>.csv` | F3 (C1, C2), F4 (C3, P5) e F2 (C4) | par × conjunto |
| `comite_<dataset>.csv` | F3 | par de C1 |

Unidades: perda = entropia cruzada média (nats); acurácia de 0 a 1; `barreira_erro_pp` em pontos percentuais. `conjunto` é `teste` ou `treino` (amostra fixa de 10 mil imagens do treino). Nos arquivos de P5, a coluna `condicao` vale `P5-C1` (sem alinhamento) ou `P5-C3` (com alinhamento). Na C4, `alpha` é o parâmetro t da curva, e as colunas `_media` se referem ao ponto do meio da curva, não à média dos pesos.

## Relatório

_(Preenchido no fim, com as mesmas cinco seções da apresentação.)_

### 1. Pergunta de Pesquisa

> Dois modelos treinados no mesmo conjunto de dados, com sementes diferentes, podem ser combinados pela média dos pesos sem perder desempenho?

**Perguntas específicas**

- **P1.** Na reta entre dois MLPs treinados com inicializações diferentes, a perda de teste sobe, ou seja, existe barreira?
- **P2.** Se a semente muda só a ordem dos dados e a inicialização é a mesma, a barreira desaparece?
- **P3.** Alinhar os neurônios dos dois modelos por permutação, antes da média, reduz a barreira?
- **P4.** Quando a média dos pesos funciona, o modelo médio chega ao desempenho do comitê (média das saídas)?
- **P5** (exploratória). Como a barreira, antes e depois do alinhamento, varia com a largura das camadas ocultas?
- **P6** (emenda de 01/12). Quando a reta entre dois modelos de inicializações diferentes tem barreira, existe um caminho curvo de perda baixa entre eles?

**Definições.** O caminho linear é θ(α) = (1 − α)·θ_A + α·θ_B, com α de 0 a 1 em passos de 0,05; o ponto α = 0,5 é o **modelo médio**. A **barreira de perda** é o maior excesso de perda no caminho em relação à interpolação das perdas dos extremos:

$$B(\theta_A, \theta_B) = \max_{\alpha \in [0,1]} \Big[ \mathcal{L}\big((1-\alpha)\theta_A + \alpha\theta_B\big) - \big((1-\alpha)\mathcal{L}(\theta_A) + \alpha\mathcal{L}(\theta_B)\big) \Big]$$

A **barreira de erro** usa a taxa de erro de teste no lugar da perda, em pontos percentuais (p.p.). Dois modelos são **linearmente conectados** quando a barreira de erro fica abaixo de 2 p.p.

**Hipóteses pré-registradas.** Cada condição tem 10 pares. A decisão usa o IC de 95% por bootstrap sobre os pares.

| ID | Hipótese | Critério de confirmação |
| --- | --- | --- |
| H1 | Modelos com inicializações diferentes não são linearmente conectados (C1) | IC da barreira média de C1 com limite inferior positivo |
| H2 | Com a mesma inicialização, a ordem dos dados sozinha não tira os modelos da mesma bacia (C2) | IC de C1 − C2 com limite inferior positivo e barreira de erro média de C2 < 2 p.p. |
| H3 | O alinhamento por permutação reduz a barreira (C3) | IC da diferença pareada C1 − C3 com limite inferior positivo |
| H4 | Mesmo alinhado, o modelo médio fica abaixo do comitê | IC da diferença pareada comitê − médio (C3) com limite inferior positivo |
| H5 | Existe um caminho curvo de perda baixa onde a reta tem barreira (C4) | IC da diferença pareada C1 − C4 com limite inferior positivo e barreira de erro média de C4 < 2 p.p. |

### 2. Motivação

**O problema.** Treinar a mesma rede duas vezes, mudando só a semente, gera pesos muito diferentes e desempenhos quase iguais. A superfície de erro tem muitos mínimos, e redes grandes chegam a soluções equivalentes a partir de inícios variados (Bishop e Bishop, 2024, §7.1). A pergunta é se essas soluções são vales isolados ou partes de uma mesma região de perda baixa. A resposta tem uso prático. Se dois modelos podem ser combinados no espaço de pesos, obtém-se **um** modelo com o custo de inferência de um só, e não um comitê com o custo de vários. É a ideia por trás do aprendizado federado, em que o servidor faz a média dos pesos dos clientes (McMahan et al., 2017), e da fusão de modelos ajustados a partir do mesmo pré-treinado (Wortsman et al., 2022).

**Por que a média pode falhar.** Trocar a ordem dos neurônios de uma camada oculta, junto com os pesos que entram e saem deles, não muda a função da rede (Bishop e Bishop, 2024, §6.2.4). Com 512 neurônios, são 512! ≈ 10^1166 ordenações equivalentes por camada. A média posição a posição de duas redes independentes mistura neurônios que fazem coisas diferentes. Já no artigo do FedAvg, a média de dois MLPs no MNIST era ruim quando eles tinham inicializações diferentes e boa quando partiam do mesmo ponto (McMahan et al., 2017, Fig. 1).

**Estado da arte.**
- **Caminhos curvos:** Garipov et al. (2018) e Draxler et al. (2018) mostraram que mínimos independentes são ligados por curvas de perda quase constante. Os modelos intermediários bons existem, mas fora da reta.
- **Conectividade linear:** Frankle et al. (2020) mediram a barreira entre cópias treinadas a partir do mesmo ponto com ruídos diferentes do SGD. Redes pequenas no MNIST ficam conectadas já desde a inicialização.
- **Alinhamento por permutação:** Entezari et al. (2022) conjecturaram que, levando em conta as permutações, quase todas as soluções do SGD ficam sem barreira. Ainsworth, Hayase e Srinivasa (2023) propuseram o *weight matching* e obtiveram barreira praticamente zero entre MLPs independentes, com efeito maior em redes mais largas. Jordan et al. (2023) mostraram que parte da barreira que sobra vem do colapso de variância das ativações. Ito, Yamada e Kumagai (2025) explicaram por que o alinhamento funciona mesmo sem aproximar muito os pesos.
- **Comitês:** o comitê faz a média das saídas e tem erro esperado nunca maior que o erro médio dos membros (Bishop e Bishop, 2024, §9.6). Ele ganha porque modelos de inicializações diferentes erram em exemplos diferentes (Fort, Hu e Lakshminarayanan, 2019).

**Lacuna e contribuição.** Esses resultados estão espalhados em trabalhos com arquiteturas, dados, otimizadores e critérios diferentes. O trabalho mais próximo, de Altıntaş et al. (2023), separa fatores num protocolo controlado, mas não estuda alinhamento, curvas nem comitês. Este projeto é uma **replicação controlada**, e não um resultado novo:
- junta as quatro condições num único protocolo, com o mesmo MLP, os mesmos hiperparâmetros e a mesma avaliação;
- separa as duas sementes (inicialização e ordem dos dados);
- compara diretamente a média dos pesos com o comitê;
- estima a incerteza sobre 10 pares por condição, com critérios definidos antes dos experimentos.

Fichamento completo, tabela "trabalho × condição" e referências conferidas: [docs/revisao_bibliografica.md](docs/revisao_bibliografica.md).

### 3. Metodologia

### 4. Resultados

### 5. Conclusões

### Resumo (passo 10 da Neuromatch)

Um parágrafo corrido que responda, sem as letras: (A) qual é o fenômeno; (B) qual é a pergunta científica central; (C) qual era a hipótese; (D) como a modelagem funcionou; (E) o que encontramos; (F) o que podemos concluir; (G) quais são as limitações e os próximos passos.

## Uso de ferramentas de IA

O plano de ensino aplica o [Guia de Integridade Acadêmica da UFG](https://ufg.br/n/185267-nova-versao-do-guia-de-integridade-academica-traz-capitulo-sobre-ia) a todas as atividades. Registrem aqui onde ferramentas de IA generativa foram usadas:

- Proposta de pesquisa e esqueleto inicial deste repositório: elaborados com auxílio do Claude (Anthropic).
- F1 (Revisão e motivação): busca e conferência das referências, rascunho da revisão bibliográfica, das seções 1 e 2 deste README e dos slides da F1 feitos com auxílio do Claude (Anthropic). Todas as referências foram conferidas na fonte, e o texto foi revisado pelo responsável.
- _(cada frente completa)_

## Referências principais

- AINSWORTH, S. K.; HAYASE, J.; SRINIVASA, S. Git Re-Basin: merging models modulo permutation symmetries. ICLR, 2023.
- BISHOP, C. M.; BISHOP, H. *Deep learning: foundations and concepts*. Springer, 2024 (seções 6.2.4, 7.1 e 9.6).
- ENTEZARI, R. et al. The role of permutation invariance in linear mode connectivity of neural networks. ICLR, 2022.
- FRANKLE, J. et al. Linear mode connectivity and the lottery ticket hypothesis. ICML, 2020.
- GARIPOV, T. et al. Loss surfaces, mode connectivity, and fast ensembling of DNNs. NeurIPS, 2018.
- JORDAN, K. et al. REPAIR: renormalizing permuted activations for interpolation repair. ICLR, 2023.
- McMAHAN, B. et al. Communication-efficient learning of deep networks from decentralized data. AISTATS, 2017.
- XIAO, H.; RASUL, K.; VOLLGRAF, R. Fashion-MNIST. arXiv:1708.07747, 2017.

Lista completa e conferida em [docs/revisao_bibliografica.md](docs/revisao_bibliografica.md#referências).

## Licença

[MIT](LICENSE).

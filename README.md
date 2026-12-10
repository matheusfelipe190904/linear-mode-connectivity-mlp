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

Todas as frentes estão implementadas: cada função tem a docstring com o passo a passo e um teste em `tests/`. Fluxo de trabalho e checklists em [CONTRIBUTING.md](CONTRIBUTING.md).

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
│   ├── interpolacao.py  F3 (pronto)
│   ├── alinhamento.py   F4 (pronto)
│   └── analise.py       F5 (pronto)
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

As mesmas cinco seções da apresentação.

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

A **barreira de erro** usa a taxa de erro de teste no lugar da perda, em pontos percentuais (p.p.). Dois modelos são **linearmente conectados** quando a barreira de erro fica abaixo de 2 p.p., o critério de Frankle et al. (2020).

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

**Dados.** Fashion-MNIST (principal) e MNIST (verificação): 60 mil imagens de treino e 10 mil de teste, 28 × 28 em tons de cinza, 10 classes. Separamos 5 mil imagens do treino para validação (só no piloto), normalizamos os pixels e achatamos cada imagem em 784 posições. Sem aumento de dados. O teste não entra em nenhuma escolha.

**Modelo e treino.** MLP 784 → 512 → 512 → 512 → 10 com ReLU e sem BatchNorm (cerca de 0,93 milhão de parâmetros), Adam com taxa 1e-3, lote de 128, 20 épocas, sem decaimento de pesos e sem parada antecipada. Os mesmos hiperparâmetros valem em todas as condições. A semente da inicialização e a da ordem dos dados são controladas por geradores separados.

**Condições.** Cada uma tem 10 pares disjuntos de modelos.

| Condição | Modelos | O que é medido |
| --- | --- | --- |
| C1 | 20 modelos, inicializações e ordens dos dados diferentes | Reta entre A e B |
| C2 | 20 modelos, mesma inicialização, ordens dos dados diferentes | Reta entre A e B |
| C3 | Pares de C1, sem treino novo | Reta entre A e B depois de alinhar os neurônios de B aos de A |
| C4 | Pares de C1, um ponto de controle treinado por par | Curva de Bézier quadrática entre A e B |
| P5 | 3 pares por largura (64, 128, 256, 512 e 1024) | Reta antes e depois do alinhamento |

**Caminho linear e barreira.** Para cada par, avaliamos θ(α) = (1 − α)·θ_A + α·θ_B em 21 valores de α (0; 0,05; …; 1), no teste inteiro e numa amostra fixa de 10 mil imagens do treino. O modelo médio é θ(0,5). A barreira é o maior excesso de perda (ou de erro, em p.p.) sobre a reta entre as perdas dos extremos (seção 1).

**Alinhamento por permutação (C3).** *Weight matching* (Ainsworth, Hayase e Srinivasa, 2023): para cada camada oculta, buscamos a permutação dos neurônios de B que maximiza a semelhança entre os pesos dos dois modelos. Com as outras camadas fixas, cada permutação é um problema de atribuição linear (algoritmo húngaro, `scipy.optimize.linear_sum_assignment`); repetimos por descida coordenada até nenhuma permutação mudar. Em todo par, um teste automático confere que o B permutado calcula a mesma função que o original.

**Curva de Bézier (C4).** φ(t) = (1 − t)²·θ_A + 2t(1 − t)·θ_c + t²·θ_B, com os extremos fixos (Garipov et al., 2018). Só o ponto de controle θ_c é treinado, para minimizar a perda média ao longo da curva: a cada minilote sorteia-se um t uniforme. θ_c começa no meio da reta, então o treino parte do caminho linear e o entorta. A curva não usa alinhamento.

**Comitê.** Média das probabilidades de saída (softmax) dos dois modelos do par (Bishop e Bishop, 2024, eq. 9.42), comparada com A, B, o modelo médio sem alinhamento (C1) e o alinhado (C3).

**Avaliação.** A métrica principal é a barreira de perda de teste; barreira de erro, acurácia do modelo médio, acurácia do comitê e barreira no treino são métricas de apoio. A incerteza é um IC de 95% por bootstrap percentil sobre os 10 pares, com 10 mil reamostragens. C1 × C3, C1 × C4 e comitê × modelo médio são comparações pareadas (mesmos pares, reamostra-se a diferença); C1 × C2 não é pareada (cada condição é reamostrada separadamente). Tudo isso está em `src/analise.py`, e `analise.gerar_relatorio(dataset)` gera as tabelas e figuras de um dataset.

### 4. Resultados

As tabelas e figuras são geradas pelo notebook [04_analise.ipynb](notebooks/04_analise.ipynb) a partir das tabelas das frentes e ficam em [resultados/](resultados/):

| Arquivo | Conteúdo |
| --- | --- |
| `tabelas/tabela1_modelos_<dataset>.csv` | Tabela 1 · acurácia de teste dos modelos por condição e largura |
| `tabelas/tabela2_barreiras_<dataset>.csv` | Tabela 2 · barreiras de perda e de erro com IC de 95% e acurácia do modelo médio |
| `tabelas/tabela3_hipoteses_<dataset>.csv` | Tabela 3 · estimativa, IC e decisão de H1 a H5 |
| `figuras/figura1_curvas_<dataset>.png` | Figura 1 · perda e erro em função de α para C1 a C4 |
| `figuras/figura2_acuracias_<dataset>.png` | Figura 2 · acurácia por par de A, B, modelos médios e comitê |
| `figuras/figura3_largura_fashion_mnist.png` | Figura 3 · barreira em função da largura, antes e depois do alinhamento |

Todos os números abaixo são do **conjunto de teste**, com IC de 95% por bootstrap sobre os 10 pares de cada condição.

**Sanidade (Tabela 1).** Os modelos dos extremos são comparáveis. No Fashion-MNIST, os 20 modelos de C1 acertam de 88,5% a 89,4% (média 89,0%), e os 20 de C2, de 88,6% a 89,4%. No MNIST, todos ficam entre 97,1% e 98,5%.

**Barreiras (Tabela 2, Fashion-MNIST).** Os modelos A e B acertam 89,0% em média, e o comitê, 89,9%.

| Condição | Barreira de perda | Barreira de erro (p.p.) | Acurácia do modelo médio | Pares conectados (< 2 p.p.) |
| --- | --- | --- | --- | --- |
| C1 · inicializações diferentes | 1,42 [1,38; 1,46] | 41,9 [39,3; 44,5] | 47,2% | 0 de 10 |
| C2 · mesma inicialização | 0,007 [0,000; 0,019] | 3,2 [2,7; 3,7] | 85,8% | 0 de 10 |
| C3 · C1 alinhado | 0,000 [0,000; 0,000] | 0,26 [0,11; 0,43] | 88,9% | 10 de 10 |
| C4 · curva de Bézier | 0,079 [0,064; 0,093] | 0,54 [0,30; 0,84] | 88,7% (ponto t = 0,5) | 10 de 10 |

![Figura 1: perda e erro de teste ao longo do caminho entre A e B](resultados/figuras/figura1_curvas_fashion_mnist.png)

**Hipóteses (Tabela 3).**

| Hipótese | Comparação | Fashion-MNIST | MNIST | Decisão |
| --- | --- | --- | --- | --- |
| H1 | Barreira de perda de C1 | 1,42 [1,38; 1,46] | 1,92 [1,90; 1,93] | Confirmada nos dois |
| H2 | C1 − C2 na barreira de perda, e barreira de erro de C2 < 2 p.p. | 1,41 [1,37; 1,45]; C2 com 3,2 p.p. | 1,90 [1,89; 1,92]; C2 com 0,8 p.p. | **Não confirmada** no Fashion-MNIST; confirmada no MNIST |
| H3 | C1 − C3 na barreira de perda (pareada) | 1,42 [1,38; 1,46] | 1,92 [1,90; 1,93] | Confirmada nos dois |
| H4 | Comitê − modelo médio de C3 na acurácia (pareada) | +1,0 p.p. [0,9; 1,2] | +0,2 p.p. [0,1; 0,3] | Confirmada nos dois |
| H5 | C1 − C4 na barreira de perda (pareada), e barreira de erro de C4 < 2 p.p. | 1,34 [1,30; 1,38]; C4 com 0,5 p.p. | 1,90 [1,89; 1,91]; C4 com 0,2 p.p. | Confirmada nos dois |

![Figura 2: acurácia por par dos extremos, dos modelos médios e do comitê](resultados/figuras/figura2_acuracias_fashion_mnist.png)

**Largura (P5, Fashion-MNIST, 3 pares por largura).** Sem alinhamento, a barreira de erro fica entre 31 e 51 p.p. em todas as larguras, sem tendência. Com alinhamento, ela cai de 4,0 p.p. (64 neurônios) para 1,0 (128), 0,6 (256 e 512) e 0,4 p.p. (1024); a barreira de perda só é positiva em 64 (0,08).

![Figura 3: barreira em função da largura, antes e depois do alinhamento](resultados/figuras/figura3_largura_fashion_mnist.png)

**Apoio: conjunto de treino.** Na amostra de 10 mil imagens de treino, as barreiras são maiores: 6,2 p.p. de erro em C2 e 1,9 p.p. em C3 (perda 0,08). No teste, o modelo médio alinhado tem perda menor que a dos extremos (0,35 contra 0,46), com a mesma acurácia.

### 5. Conclusões

**Resposta à pergunta.** Depende de onde os modelos começam.
- **Inicializações diferentes:** a média direta dos pesos não funciona. O modelo médio cai de 89% para 47% de acurácia (H1).
- **Mesma inicialização:** quase funciona. A perda não tem barreira, mas o modelo médio erra 3,2 p.p. a mais no Fashion-MNIST, acima do limiar de 2 p.p. fixado antes (H2 não confirmada). No MNIST, mais fácil, são 0,8 p.p. (H2 confirmada).
- **Depois de alinhar os neurônios:** funciona. O modelo médio acerta 88,9%, a 0,1 p.p. dos modelos originais (H3).
- **Sem alinhar, mas fora da reta:** existem modelos intermediários bons. O ponto do meio da curva de Bézier acerta 88,7% (H5).

**Resposta a cada pergunta específica** (Fashion-MNIST; na apresentação, as perguntas e o que esperávamos aparecem na parte 1, e as respostas, nos resultados).

| Pergunta | O que esperávamos | Onde se testa | Resposta |
| --- | --- | --- | --- |
| P1 · Com inicializações diferentes, a média perde desempenho? | Sim (H1) | C1 | Sim: o modelo médio acerta 47,2%, contra 89,0% dos extremos; barreira de erro de 41,9 p.p. H1 confirmada |
| P2 · Com a mesma inicialização, a média funciona? | Sim (H2) | C1 × C2 | Quase: 85,8%, barreira de erro de 3,2 p.p., acima do limiar de 2 p.p. H2 não confirmada (no MNIST, 0,8 p.p.: confirmada) |
| P3 · Alinhar os neurônios antes da média ajuda? | Sim (H3) | C1 × C3, nos mesmos pares | Sim: 88,9%, barreira de erro de 0,26 p.p. H3 confirmada |
| P4 · A média alinhada alcança o comitê? | Não (H4) | C3 × comitê, nos mesmos pares | Não: o comitê acerta 89,9%, +1,0 p.p. H4 confirmada |
| P5 · Como a largura da rede influi? | Exploratória, sem hipótese | P5 (C1 e C3 com 64 a 1.024 neurônios) | Sem alinhar, 31 a 51 p.p. em toda largura; alinhada, a barreira cai de 4,0 para 0,4 p.p. Descrição, não teste (3 pares por largura) |
| P6 · Há um caminho fora da reta sem essa perda? | Sim (H5) | C1 × C4, nos mesmos pares | Sim: o meio da curva acerta 88,7%, barreira de erro de 0,54 p.p. H5 confirmada |

**Leitura pelos cenários pré-registrados** (seção 6 da proposta):
- **H1 confirmada:** a reta entre modelos independentes passa por regiões de perda alta.
- **H2 não confirmada no Fashion-MNIST:** partindo dos mesmos pesos, a ordem dos dados basta para afastar um pouco os modelos. Eles ficam na mesma região de perda baixa (barreira de perda ≈ 0), mas não perto o bastante para a média manter a acurácia. No MNIST, ficam conectados, como em Frankle et al. (2020).
- **H3 confirmada:** quase toda a barreira vem da simetria de permutação, e o alinhamento funciona melhor em redes mais largas (P5), como em Ainsworth, Hayase e Srinivasa (2023).
- **H4 confirmada:** o comitê ainda ganha 1,0 p.p., mas roda dois modelos a cada previsão; a média alinhada roda um.
- **H5 confirmada:** para a pergunta original do grupo, a resposta é sim. Os modelos intermediários de perda baixa existem, por um caminho curvo.

**Limitações.**
- Uma família de rede (MLP sem BatchNorm) e dois conjuntos de dados simples.
- Um otimizador (Adam) e um conjunto de hiperparâmetros. Altıntaş et al. (2023) relatam que o Adam prejudica a conectividade linear.
- 10 pares por condição e 3 por largura na P5.
- O *weight matching* é uma heurística.
- A C4 testa uma única família de curvas (Bézier quadrática).
- O limiar de 2 p.p. segue Frankle et al. (2020); com outro limiar, a decisão da H2 no Fashion-MNIST mudaria (com 4 p.p., ela passaria).

**Próximos passos.**
- Repetir com SGD.
- Curvas entre modelos já alinhados e com mais pontos de controle.
- Redes convolucionais com BatchNorm, com a correção REPAIR (Jordan et al., 2023).
- Média de mais de dois modelos.

### Resumo (passo 10 da Neuromatch)

Redes treinadas com sementes diferentes chegam a desempenhos iguais com pesos muito diferentes. Perguntamos se dois desses modelos podem ser combinados pela média dos pesos sem perder desempenho. Esperávamos que a média falhasse entre inicializações diferentes e funcionasse com a mesma inicialização ou depois de alinhar os neurônios por permutação, e que houvesse um caminho curvo de perda baixa entre modelos independentes. Treinamos 104 MLPs no Fashion-MNIST e no MNIST, com sementes separadas para a inicialização e para a ordem dos dados. Para 10 pares por condição, medimos a perda e o erro de teste em 21 pontos da reta entre os pesos, antes e depois do *weight matching*, treinamos uma curva de Bézier entre os mesmos pares e comparamos o modelo médio com o comitê. No Fashion-MNIST, a média de modelos independentes acerta 47%, contra 89% dos originais; com a mesma inicialização, 85,8%, uma barreira de 3,2 p.p., acima do limiar de 2 p.p.; depois do alinhamento, 88,9%; o meio da curva, 88,7%; e o comitê, 89,9%. A barreira vem quase toda da simetria de permutação: alinhados, ou por um caminho curvo, os modelos ficam conectados, e o comitê ainda ganha 1 p.p. ao custo de rodar dois modelos. Os resultados valem para um MLP pequeno, dois conjuntos simples e um otimizador (Adam); os próximos passos são testar o SGD, redes convolucionais com BatchNorm e curvas entre modelos alinhados.

## Uso de ferramentas de IA

O plano de ensino aplica o [Guia de Integridade Acadêmica da UFG](https://ufg.br/n/185267-nova-versao-do-guia-de-integridade-academica-traz-capitulo-sobre-ia) a todas as atividades. Registrem aqui onde ferramentas de IA generativa foram usadas:

- Proposta de pesquisa e esqueleto inicial deste repositório: elaborados com auxílio do Claude (Anthropic).
- F1 (Revisão e motivação): busca e conferência das referências, rascunho da revisão bibliográfica, das seções 1 e 2 deste README e dos slides da F1 feitos com auxílio do Claude (Anthropic). Todas as referências foram conferidas na fonte, e o texto foi revisado pelo responsável.
- F5 (Análise e integração): implementação de `src/analise.py`, dos testes em `tests/test_analise_relatorio.py`, do notebook 04 e da seção 3 deste README feita com auxílio do Claude (Anthropic) e revisada pelo responsável.
- F2 (Treinamento e curva de Bézier): implementação de `src/treino.py`, `src/curvas.py`, dos testes e dos notebooks 01 e 05 feita com auxílio do Claude (Anthropic) e revisada pelo responsável.
- Seções 4 e 5 e resumo deste README, notebook 00, tabelas e figuras finais em `resultados/` e slides de Metodologia, Resultados e Conclusões: rascunho com auxílio do Claude (Anthropic), revisado pelo grupo.
- F3 e F4: _(André e Ivo completam)_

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

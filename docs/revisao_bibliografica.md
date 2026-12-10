# Revisão bibliográfica: média de pesos e conectividade entre redes

Frente F1 (Revisão e motivação) · Yago Coqueiro · versão de 05/12/2026.

Este documento reúne os trabalhos que sustentam a pergunta do grupo, mostra onde cada um entra no nosso protocolo (condições C1 a C4, comitê e varredura de largura P5) e registra a busca por trabalhos recentes pedida na seção 3.3 da proposta. A versão resumida está na seção 2 do [README](../README.md#2-motivação).

**Como as referências foram conferidas.** Cada trabalho foi checado na fonte (arXiv, OpenReview, anais do evento ou PMLR): título, autores, ano e local de publicação. Os resumos abaixo se baseiam no resumo, na introdução e nas figuras principais de cada artigo. Os números de seção do livro de Bishop e Bishop devem ser conferidos no exemplar do grupo antes da entrega.

---

## 1. O problema em uma frase

Treinar a mesma rede duas vezes, mudando só a semente, produz duas redes com acurácia quase igual e pesos muito diferentes. A pergunta é se o ponto do meio entre elas, a média dos pesos, também é uma boa rede. A literatura responde em quatro partes:

1. **A reta entre duas soluções independentes costuma passar por uma região de perda alta** (barreira). → C1
2. **Se as duas redes partem da mesma inicialização, a barreira pode sumir.** → C2
3. **Boa parte da barreira vem da simetria de permutação dos neurônios.** Alinhando os neurônios antes da média, a barreira cai. → C3 e P5
4. **Mesmo sem alinhamento, existem caminhos curvos de perda baixa** entre as soluções. → C4

O comitê (média das saídas) é a referência de desempenho: ele quase sempre funciona, mas custa duas inferências. → H4

---

## 2. Fichamento por tema

### 2.1 Paisagem de perda: de onde vem a pergunta

**Goodfellow, Vinyals e Saxe (2015).** *Qualitatively characterizing neural network optimization problems* (ICLR). [arXiv:1412.6544](https://arxiv.org/abs/1412.6544)
- **Pergunta:** o que acontece com a perda na reta entre a inicialização e a solução final?
- **Resultado:** em muitas redes, a perda cai de forma suave ao longo dessa reta, sem obstáculos.
- **Ligação conosco:** é a origem da técnica de **interpolação linear no espaço de pesos**, a mesma ferramenta que usamos. A diferença é que nós interpolamos entre duas soluções finais, e não entre o início e o fim do treino.

**Li, Xu, Taylor, Studer e Goldstein (2018).** *Visualizing the loss landscape of neural nets* (NeurIPS). [arXiv:1712.09913](https://arxiv.org/abs/1712.09913)
- **Contribuição:** visualizações 2D e 3D da superfície de perda, com "normalização por filtro" para tornar as figuras comparáveis entre redes.
- **Ligação conosco:** dá a imagem intuitiva de "vales" que usamos na motivação. Serve para ilustrar, não como evidência das nossas hipóteses.

**Bishop e Bishop (2024).** *Deep learning: foundations and concepts* (Springer). Livro-texto da disciplina.
- §7.1 (superfícies de erro): a superfície tem muitos mínimos, e redes grandes chegam a soluções de desempenho parecido a partir de inícios diferentes.
- §6.2.4 (simetrias no espaço de pesos): com M neurônios ocultos há M! reordenações equivalentes por camada; com tanh, as trocas de sinal elevam o total a M!·2^M.
- §9.6 (comitês): a média das saídas tem erro esperado nunca maior que o erro médio dos membros.
- **Ligação conosco:** é a ponte entre o tema e a ementa (itens 3 e 5).

### 2.2 Caminhos curvos de perda baixa (→ C4, H5)

**Garipov, Izmailov, Podoprikhin, Vetrov e Wilson (2018).** *Loss surfaces, mode connectivity, and fast ensembling of DNNs* (NeurIPS). [arXiv:1802.10026](https://arxiv.org/abs/1802.10026)
- **Pergunta:** dois mínimos treinados de forma independente estão isolados?
- **Método:** treinam uma curva (poligonal com uma dobra, ou Bézier quadrática) entre os dois mínimos. Os extremos ficam fixos e só o ponto de controle é otimizado, sorteando um ponto t da curva a cada passo.
- **Resultado:** a perda e o erro ficam quase constantes ao longo da curva, enquanto a reta tem barreira. Os autores também propõem o *Fast Geometric Ensembling*.
- **Ligação conosco:** **a C4 replica exatamente esse método** (Bézier quadrática, `src/curvas.py`) nos pares de C1.

**Draxler, Veschgini, Salmhofer e Hamprecht (2018).** *Essentially no barriers in neural network energy landscape* (ICML). [arXiv:1803.00885](https://arxiv.org/abs/1803.00885)
- **Método:** usam o *nudged elastic band* (AutoNEB), um método da física de superfícies de energia, para achar o caminho de menor energia entre dois mínimos.
- **Resultado:** obtido de forma independente e ao mesmo tempo que o de Garipov. Os mínimos ficam ligados por caminhos com "essencialmente nenhuma barreira".
- **Ligação conosco:** confirma de forma independente a previsão de H5.

**Tatro, Chen, Das, Melnyk, Sattigeri e Lai (2020).** *Optimizing mode connectivity via neuron alignment* (NeurIPS). [arXiv:2009.02439](https://arxiv.org/abs/2009.02439)
- **Ideia:** os métodos de curva ignoram a simetria de permutação. Alinhar os neurônios dos extremos **antes** de treinar a curva gera caminhos melhores.
- **Ligação conosco:** é exatamente o item "curvas entre modelos já alinhados" dos nossos **trabalhos futuros** (seção 6.2 da proposta). A nossa C4 é deliberadamente sem alinhamento.

### 2.3 Conectividade linear e o ruído do SGD (→ C1, C2, H1, H2)

**McMahan, Moore, Ramage, Hampson e Agüera y Arcas (2017).** *Communication-efficient learning of deep networks from decentralized data* (AISTATS). [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
- **Contribuição principal:** o FedAvg. No aprendizado federado, o servidor faz a média dos pesos de modelos treinados em clientes diferentes.
- **Detalhe que nos interessa:** a Figura 1 do artigo mede a perda da média ponderada de dois MLPs no MNIST. Com **inicializações diferentes**, a média é ruim; com a **mesma inicialização**, a média é até melhor que os modelos originais.
- **Ligação conosco:** é um precedente direto e pequeno do contraste **C1 × C2**. O FedAvg só funciona porque todos os clientes partem do mesmo modelo global.

**Frankle, Dziugaite, Roy e Carbin (2020).** *Linear mode connectivity and the lottery ticket hypothesis* (ICML). [arXiv:1912.05671](https://arxiv.org/abs/1912.05671)
- **Pergunta:** a partir de que ponto do treino o resultado fica "estável" ao ruído do SGD (ordem dos dados e aumento de dados)?
- **Método:** treinam duas cópias da mesma rede a partir de um mesmo ponto, com ruídos diferentes, e medem a barreira de erro na reta entre elas ("análise de instabilidade").
- **Resultado:** redes pequenas no MNIST (LeNet) são estáveis já desde a inicialização. Redes maiores só ficam estáveis a partir de um ponto no início do treino.
- **Ligação conosco:** **a C2 é a análise de instabilidade a partir da inicialização** num MLP. A barreira de erro, a ideia de chamar de "conectados" os pares com barreira aproximadamente zero e o próprio limiar de 2 p.p. vêm daqui: "Empirically, we consider instability < 2% to be stable; this margin accounts for noise and matches increases in error along paths found by Draxler et al. (2018, Table B.1) and Garipov et al. (2018, Table 2)" (Seção 2). Uma diferença pequena: Frankle mede o pico de erro menos a média dos erros dos extremos; nós medimos o maior excesso sobre a reta entre os erros dos extremos. Com extremos de erro parecido, como os nossos, as duas medidas quase coincidem.
- **Detalhe útil:** o "LeNet" do Frankle no MNIST tem 266 mil parâmetros, sem convolução nem BatchNorm, treinado com Adam, ou seja, um MLP (o LeNet-300-100). É o único caso estável já na inicialização (o erro sobe menos de 1 ponto), como a nossa C2 no MNIST (0,8 p.p.).

**Altıntaş, Bachmann, Noci e Hofmann (2023).** *Disentangling linear mode-connectivity* (NeurIPS 2023 Workshop UniReps). [arXiv:2312.09832](https://arxiv.org/abs/2312.09832)
- **Pergunta:** que fatores (arquitetura, otimização, dados) fazem a conectividade linear aparecer ou sumir?
- **Método:** partem da regressão logística e acrescentam complexidade aos poucos.
- **Resultados:** o menor caso não linear com conectividade robusta é um MLP de uma camada oculta com ReLU. **O Adam quebra a conectividade mais que o SGD**, mas ela volta ajustando a taxa de aprendizado e usando aquecimento (*warm-up*).
- **Ligação conosco:** é o trabalho mais próximo do nosso em espírito, por separar fatores num protocolo controlado. **Atenção:** nós treinamos com Adam (lr = 1e-3, sem aquecimento), então uma barreira em C2 pode vir em parte do otimizador. Isso reforça a limitação "um único conjunto de hiperparâmetros" (seção 6.1) e o trabalho futuro "SGD × Adam" (seção 6.2).

### 2.4 Simetria de permutação e alinhamento (→ C3, P5, H3)

**Entezari, Sedghi, Saukh e Neyshabur (2022).** *The role of permutation invariance in linear mode connectivity of neural networks* (ICLR). [arXiv:2110.06296](https://arxiv.org/abs/2110.06296)
- **Conjectura:** levando em conta as permutações, a maioria das soluções do SGD não tem barreira entre si.
- **Evidência:** a barreira cai com a largura da rede; uma busca por permutações (*simulated annealing*) reduz a barreira; há um resultado teórico para redes de duas camadas largas na inicialização.
- **Ligação conosco:** dá a hipótese de fundo de **C3** e a previsão de que o efeito cresce com a largura (**P5**).

**Ainsworth, Hayase e Srinivasa (2023).** *Git Re-Basin: merging models modulo permutation symmetries* (ICLR). [arXiv:2209.04836](https://arxiv.org/abs/2209.04836)
- **Contribuição:** três algoritmos para achar a permutação que alinha B com A: *activation matching*, ***weight matching*** (descida coordenada, uma atribuição linear por camada) e *straight-through estimator*.
- **Resultados:** barreira praticamente zero entre MLPs independentes no MNIST; primeira demonstração de barreira zero entre ResNets independentes no CIFAR-10, desde que as redes sejam largas o bastante. O efeito cresce com a largura.
- **Ligação conosco:** **a C3 usa o weight matching deste artigo** (`src/alinhamento.py`), e a P5 testa a afirmação sobre largura num MLP. **É o artigo central da nossa pergunta.**

**Singh e Jaggi (2020).** *Model fusion via optimal transport* (NeurIPS). [arXiv:1910.05653](https://arxiv.org/abs/1910.05653)
- **Ideia:** alinhar neurônios com transporte ótimo, permitindo correspondências "suaves" (um neurônio de B dividido entre vários de A), antes de fundir os modelos.
- **Ligação conosco:** é uma alternativa ao weight matching que não usamos. Ajuda a explicar que "alinhar" é uma família de métodos.

**Jordan, Sedghi, Saukh, Entezari e Neyshabur (2023).** *REPAIR: renormalizing permuted activations for interpolation repair* (ICLR). [arXiv:2211.08403](https://arxiv.org/abs/2211.08403)
- **Problema:** mesmo alinhadas, as redes interpoladas sofrem **colapso de variância**: as ativações do modelo médio ficam com variância menor que as dos extremos, e isso explica boa parte da barreira residual.
- **Solução:** reescalar as ativações do modelo interpolado (REPAIR).
- **Ligação conosco:** explica por que pode sobrar barreira em C3 mesmo com um bom alinhamento. É um trabalho futuro na proposta.

**Ito, Yamada e Kumagai (2025a).** *Analysis of linear mode connectivity via permutation-based weight matching: with insights into other permutation search methods* (ICLR). [arXiv:2402.04051](https://arxiv.org/abs/2402.04051)
- **Resultado:** o weight matching **não** funciona por aproximar muito os pesos (a distância cai no máximo uns 20%). Ele funciona por alinhar as direções dos **vetores singulares de maior valor singular** de cada camada.
- **Ligação conosco:** responde à pergunta "por que a média alinhada funciona se os pesos continuam diferentes?". É bom para as perguntas da banca.

**Ito, Yamada e Kumagai (2025b).** *Linear mode connectivity between multiple models modulo permutation symmetries* (ICML). [OpenReview](https://openreview.net/pdf?id=qaJuLzY6iL)
- **Resultado:** estende a conectividade linear para mais de dois modelos ao mesmo tempo e propõe o STE-MM.
- **Ligação conosco:** corresponde ao trabalho futuro "média de mais de dois modelos".

### 2.5 Teoria e generalizações recentes

**Ferbach, Goujaud, Gidel e Dieuleveut (2024).** *Proving linear mode connectivity of neural networks via optimal transport* (AISTATS, PMLR v. 238). [arXiv:2310.19103](https://arxiv.org/abs/2310.19103)
- **Resultado:** prova que, com alta probabilidade, duas redes de duas camadas largas o bastante, treinadas com SGD, ficam linearmente conectadas **depois de uma permutação**. Dá também limites de largura para redes profundas.
- **Ligação conosco:** é a justificativa teórica de por que a largura importa (P5).

**Zhou, Yang, Yang, Yan e Hu (2023).** *Going beyond linear mode connectivity: the layerwise linear feature connectivity* (NeurIPS). [arXiv:2307.08286](https://arxiv.org/abs/2307.08286)
- **Resultado:** sempre que duas redes são linearmente conectadas, as **ativações de cada camada** também se interpolam de forma linear.

**Adilova, Andriushchenko, Kamp, Fischer e Jaggi (2024).** *Layer-wise linear mode connectivity* (ICLR). [arXiv:2307.06966](https://arxiv.org/abs/2307.06966)
- **Resultado:** interpolando **uma camada de cada vez**, muitos modelos não têm barreira, mesmo quando a interpolação da rede inteira tem. Os autores discutem consequências para a média parcial no aprendizado federado.

**Theus, Cabodi, Anagnostidis, Orvieto, Singh e Boeva (2025).** *Generalized linear mode connectivity for Transformers* (NeurIPS, oral). [arXiv:2506.22712](https://arxiv.org/abs/2506.22712)
- **Resultado:** indo além das permutações (para transformações ortogonais e inversíveis), os autores encontram caminhos de barreira baixa ou zero entre Vision Transformers e GPT-2 treinados de forma independente.
- **Ligação conosco:** mostra que a pergunta continua aberta e relevante em modelos grandes. Os Transformers estão fora do nosso escopo (seção 7.2).

### 2.6 Média de pesos × comitês e aplicações (→ H4 e motivação)

**Fort, Hu e Lakshminarayanan (2019).** *Deep ensembles: a loss landscape perspective*. [arXiv:1912.02757](https://arxiv.org/abs/1912.02757)
- **Resultado:** modelos de inicializações diferentes caem em **modos diferentes** e erram em exemplos diferentes (diversidade funcional). Amostras tiradas de dentro de um mesmo modo são bem menos diversas.
- **Ligação conosco:** explica **por que o comitê ganha** (H4). A diversidade que faz o comitê funcionar é a mesma que faz a média de pesos falhar.

**Izmailov, Podoprikhin, Garipov, Vetrov e Wilson (2018).** *Averaging weights leads to wider optima and better generalization* (UAI). [arXiv:1803.05407](https://arxiv.org/abs/1803.05407)
- **SWA:** faz a média de pesos de pontos de **uma única** trajetória de treino. Funciona porque esses pontos estão no mesmo vale.
- **Ligação conosco:** é o contraste com a nossa pergunta, que é a média entre trajetórias **diferentes**.

**Wang, Yurochkin, Sun, Papailiopoulos e Khazaeni (2020).** *Federated learning with matched averaging* (ICLR). [arXiv:2002.06440](https://arxiv.org/abs/2002.06440)
- **Ideia:** a média coordenada a coordenada do FedAvg perde desempenho por causa da invariância a permutações. O FedMA **casa os neurônios** dos clientes, camada por camada, antes de tirar a média.
- **Ligação conosco:** é a aplicação prática de C3 no aprendizado federado, e a melhor resposta para "para que serve isso fora da sala de aula?".

**Wortsman et al. (2022).** *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time* (ICML). [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
- **Resultado:** a média dos pesos de vários ajustes finos de um **mesmo** modelo pré-treinado melhora a acurácia sem custo extra de inferência.
- **Ligação conosco:** funciona porque todos partem do mesmo ponto, como na C2. É o argumento de custo da motivação: o desempenho de um comitê com o custo de um único modelo.

---

## 3. Tabela-síntese: trabalho × condição do nosso estudo

| Trabalho | C1 | C2 | C3 | C4 | P5 | Comitê |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| Goodfellow et al. (2015) | ● | | | | | |
| McMahan et al. (2017), Fig. 1 | ● | ● | | | | |
| Garipov et al. (2018); Draxler et al. (2018) | ● | | | ● | | |
| Izmailov et al. (2018), SWA | | ● | | | | |
| Fort et al. (2019) | ● | | | | | ● |
| Frankle et al. (2020) | | ● | | | | |
| Tatro et al. (2020) | | | ● | ● | | |
| Singh e Jaggi (2020); Wang et al. (2020) | | | ● | | | |
| Entezari et al. (2022) | ● | | ● | | ● | |
| Wortsman et al. (2022) | | ● | | | | ● |
| Ainsworth et al. (2023) | ● | | ● | | ● | |
| Jordan et al. (2023) | | | ● | | | |
| Altıntaş et al. (2023) | ● | ● | | | | |
| Ferbach et al. (2024) | | | ● | | ● | |
| Ito et al. (2025a, b) | | | ● | | | |

---

## 4. Lacuna e contribuição

**O que já se sabe.** Cada peça da nossa pergunta já foi estudada: a barreira entre soluções independentes, o efeito da mesma inicialização, o alinhamento por permutação, a largura e as curvas. Nenhum desses resultados é inédito, e o trabalho não deve ser apresentado como se fosse.

**O que fazemos de diferente.** As peças estão espalhadas em artigos com arquiteturas, dados, otimizadores e critérios diferentes. O nosso estudo:

1. junta C1, C2, C3 e C4 **num único protocolo**, com a mesma arquitetura, os mesmos hiperparâmetros e a mesma avaliação;
2. **separa as duas "sementes"** (inicialização e ordem dos dados) com geradores independentes, o que muitos trabalhos não deixam explícito;
3. compara diretamente a **média dos pesos com o comitê** nos mesmos pares;
4. reporta **incerteza** (IC de 95% por bootstrap sobre 10 pares), com hipóteses e critérios **pré-registrados** antes dos experimentos;
5. repete o estudo no **MNIST** como verificação.

**Posicionamento honesto.** É uma **replicação controlada e didática**, no espírito do *Example Deep Learning Project* da Neuromatch, e não um resultado novo. O trabalho mais próximo encontrado é o de Altıntaş et al. (2023), que também separa fatores num protocolo controlado, mas não estuda alinhamento, curvas nem o comitê.

---

## 5. Pontos para a apresentação e para as perguntas da banca

- **Tamanho da simetria:** 512! ≈ 10^1166 ordenações equivalentes por camada oculta. Com três camadas, (512!)^3 ≈ 10^3500 redes que calculam exatamente a mesma função.
- **ReLU também tem simetria de reescala:** multiplicar os pesos de entrada de um neurônio por c > 0 e dividir os de saída por c não muda a função. A troca de sinal da tanh não vale para a ReLU, mas essa reescala vale. O weight matching trata só da permutação.
- **Adam × SGD:** Altıntaş et al. (2023) relatam que o Adam prejudica a conectividade linear. Como usamos Adam, uma barreira em C2 não pode ser atribuída só à ordem dos dados.
- **Por que sem BatchNorm:** com BatchNorm, o modelo interpolado precisa recalcular as estatísticas das camadas, o que adicionaria uma variável ao estudo (seção 4.2 da proposta; Jordan et al., 2023).
- **Por que o comitê ganha:** os modelos erram em exemplos diferentes (Fort et al., 2019). A média das saídas aproveita essa diversidade, e a média dos pesos a destrói.

---

## Referências

ADILOVA, L.; ANDRIUSHCHENKO, M.; KAMP, M.; FISCHER, A.; JAGGI, M. Layer-wise linear mode connectivity. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2024.

AINSWORTH, S. K.; HAYASE, J.; SRINIVASA, S. Git Re-Basin: merging models modulo permutation symmetries. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2023.

ALTINTAŞ, G. S.; BACHMANN, G.; NOCI, L.; HOFMANN, T. Disentangling linear mode-connectivity. In: NeurIPS 2023 WORKSHOP ON UNIFYING REPRESENTATIONS IN NEURAL MODELS (UniReps), 2023.

BISHOP, C. M.; BISHOP, H. **Deep learning: foundations and concepts**. Cham: Springer, 2024.

DRAXLER, F.; VESCHGINI, K.; SALMHOFER, M.; HAMPRECHT, F. A. Essentially no barriers in neural network energy landscape. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML), 2018.

ENTEZARI, R.; SEDGHI, H.; SAUKH, O.; NEYSHABUR, B. The role of permutation invariance in linear mode connectivity of neural networks. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2022.

FERBACH, D.; GOUJAUD, B.; GIDEL, G.; DIEULEVEUT, A. Proving linear mode connectivity of neural networks via optimal transport. In: INTERNATIONAL CONFERENCE ON ARTIFICIAL INTELLIGENCE AND STATISTICS (AISTATS), 2024. PMLR, v. 238, p. 3853–3861.

FORT, S.; HU, H.; LAKSHMINARAYANAN, B. Deep ensembles: a loss landscape perspective. arXiv:1912.02757, 2019.

FRANKLE, J.; DZIUGAITE, G. K.; ROY, D. M.; CARBIN, M. Linear mode connectivity and the lottery ticket hypothesis. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML), 2020.

GARIPOV, T.; IZMAILOV, P.; PODOPRIKHIN, D.; VETROV, D.; WILSON, A. G. Loss surfaces, mode connectivity, and fast ensembling of DNNs. In: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 2018.

GOODFELLOW, I. J.; VINYALS, O.; SAXE, A. M. Qualitatively characterizing neural network optimization problems. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2015.

ITO, A.; YAMADA, M.; KUMAGAI, A. Analysis of linear mode connectivity via permutation-based weight matching: with insights into other permutation search methods. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2025a.

ITO, A.; YAMADA, M.; KUMAGAI, A. Linear mode connectivity between multiple models modulo permutation symmetries. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML), 2025b.

IZMAILOV, P.; PODOPRIKHIN, D.; GARIPOV, T.; VETROV, D.; WILSON, A. G. Averaging weights leads to wider optima and better generalization. In: CONFERENCE ON UNCERTAINTY IN ARTIFICIAL INTELLIGENCE (UAI), 2018.

JORDAN, K.; SEDGHI, H.; SAUKH, O.; ENTEZARI, R.; NEYSHABUR, B. REPAIR: renormalizing permuted activations for interpolation repair. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2023.

LI, H.; XU, Z.; TAYLOR, G.; STUDER, C.; GOLDSTEIN, T. Visualizing the loss landscape of neural nets. In: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 2018.

McMAHAN, B.; MOORE, E.; RAMAGE, D.; HAMPSON, S.; AGÜERA Y ARCAS, B. Communication-efficient learning of deep networks from decentralized data. In: INTERNATIONAL CONFERENCE ON ARTIFICIAL INTELLIGENCE AND STATISTICS (AISTATS), 2017.

SINGH, S. P.; JAGGI, M. Model fusion via optimal transport. In: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 2020.

TATRO, N. J.; CHEN, P.-Y.; DAS, P.; MELNYK, I.; SATTIGERI, P.; LAI, R. Optimizing mode connectivity via neuron alignment. In: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 2020.

THEUS, A.; CABODI, A.; ANAGNOSTIDIS, S.; ORVIETO, A.; SINGH, S. P.; BOEVA, V. Generalized linear mode connectivity for Transformers. In: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 2025.

WANG, H.; YUROCHKIN, M.; SUN, Y.; PAPAILIOPOULOS, D.; KHAZAENI, Y. Federated learning with matched averaging. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2020.

WORTSMAN, M. et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML), 2022.

ZHOU, Z.; YANG, Y.; YANG, X.; YAN, J.; HU, W. Going beyond linear mode connectivity: the layerwise linear feature connectivity. In: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 2023.

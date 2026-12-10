# Roteiro da F1: fenômeno, pergunta, por que a média falha, literatura, lacuna e hipóteses

Apresentador: Yago Coqueiro · 6 minutos · cerca de 760 palavras, 5 min 50 s a 130 palavras por minuto.

O texto de cada slide abaixo vai para as notas do apresentador no `.pptx`: o `build_pptx.js` lê este arquivo. Não é para decorar. Use como guia e fale com as suas palavras. Os tempos são o ponto em que o slide deve terminar.

<!-- O build usa os títulos "## Abertura", "## Slide N" e "## Perguntas prováveis"; mantenha esse formato. -->

## Abertura · capa, sumário e divisor do grupo (até 0:20)

Boa tarde. Somos o grupo da média de pesos. Eu começo com a motivação e a pergunta de pesquisa; depois o Matheus mostra a metodologia, o André e o Ivo, as técnicas, e o Luccas, os resultados.

## Slide 1 · Treine a mesma rede duas vezes (até 1:25)

A tarefa é classificar imagens de roupas do Fashion-MNIST em dez classes, com um MLP de três camadas ocultas de 512 neurônios. Treinamos essa rede duas vezes, mudando só as sementes: os números que fixam os sorteios do treino, uma para os pesos iniciais e outra para a ordem em que as imagens são vistas. A rede A acerta 89,4% do teste e a rede B, 89,0%. Nos 20 modelos que treinamos assim, a acurácia vai de 88,5% a 89,4%. O desempenho é praticamente o mesmo, mas os 932 mil pesos de A e de B são completamente diferentes. Na figura, cada ponto representa um conjunto de pesos e a cor é a perda: A e B são dois mínimos distintos. O ponto do meio da reta entre eles é a média dos pesos. A questão é como esse modelo se sai.

## Slide 2 · Pergunta central (até 2:25)

Essa é a nossa pergunta central: dois modelos treinados com sementes diferentes podem ser combinados pela média dos pesos sem perder desempenho? Hoje há duas formas de juntar A e B. A primeira é o comitê: rodamos as duas redes e tiramos a média das probabilidades que elas dão a cada classe. Funciona, mas cada previsão custa duas redes. A segunda é a média dos pesos: somamos os pesos de A e B posição a posição e dividimos por dois. Sai uma rede só, com o custo de uma. A média dos pesos já é usada na prática: no aprendizado federado, o servidor faz a média dos pesos de modelos treinados em aparelhos diferentes, o FedAvg; e nas *model soups*, a média de ajustes de um mesmo modelo pré-treinado melhora a acurácia sem custo extra.

## Slide 3 · Por que a média pode falhar (até 3:25)

Mas há um motivo para a média falhar. Dentro de uma camada, a ordem dos neurônios não importa: se eu trocar dois neurônios de posição, junto com os pesos que entram e saem deles, a rede calcula exatamente a mesma função. O Bishop chama isso de simetria no espaço de pesos. Com 512 neurônios, são 512 fatorial ordenações equivalentes por camada, um número com 1.167 dígitos. Então a rede B pode ter aprendido os mesmos detectores da rede A em outra ordem, e a média posição a posição mistura neurônios que detectam coisas diferentes. Isso já aparecia no artigo do FedAvg, em 2017: a média de dois MLPs no MNIST era ruim quando eles começavam de pesos diferentes e boa quando começavam dos mesmos.

## Slide 4 · O que a literatura já mostrou (até 4:25)

A literatura já respondeu partes dessa pergunta. Em 2017, o FedAvg mostrou o contraste entre inicializações diferentes e iguais. Em 2018, Garipov e colegas mostraram que entre dois mínimos existe uma curva de perda baixa: os modelos intermediários bons existem, só que fora da reta. Em 2020, Frankle e colegas mostraram que, em redes pequenas que partem dos mesmos pesos, a média funciona mesmo quando elas veem os dados em ordens diferentes. Em 2022, Entezari e colegas conjecturaram que, se reordenarmos os neurônios, a média passa a funcionar quase sempre. E em 2023, o Git Re-Basin, de Ainsworth e colegas, fez isso: reordenou os neurônios de B para combinarem com os de A antes da média, e o modelo médio voltou a ser praticamente tão bom quanto os originais, principalmente em redes largas.

## Slide 5 · Lacuna e contribuição (até 4:50)

Esses resultados vêm de arquiteturas, dados e otimizadores diferentes. Nós refazemos as quatro situações num único protocolo, separamos a semente da inicialização da semente da ordem dos dados e comparamos a média com o comitê nos mesmos pares, com intervalo de confiança sobre dez pares. É uma replicação controlada, não um resultado novo.

## Slide 6 · Perguntas específicas e hipóteses (até 5:55)

A pergunta central se divide em seis perguntas, e para cada uma registramos, antes dos experimentos, o que esperávamos. Com inicializações diferentes, esperávamos que a média perdesse desempenho: o modelo médio seria pior que A e B. Com a mesma inicialização, esperávamos que a média funcionasse. Alinhando os neurônios antes da média, esperávamos que o modelo médio perdesse menos, mas que o comitê continuasse melhor. A largura da rede é exploratória: não registramos hipótese. E esperávamos que existisse um caminho fora da reta, uma curva, em que a perda ficasse baixa. Para medir tudo isso usamos a barreira: o quanto a perda sobe no meio do caminho entre A e B, acima da linha que liga as perdas de A e B. Barreira zero quer dizer que a média funciona. Agora o Matheus mostra como testamos isso.

## Perguntas prováveis

- **Por que a H2 não se confirmou no Fashion-MNIST?** Na mesma inicialização (C2), a barreira de perda é quase zero (0,007), então os dois modelos estão na mesma região de perda baixa. Mas o modelo médio erra 3,2 p.p. a mais, acima do limiar de 2 p.p. A literatura é compatível: Frankle et al. (2020) mostram que essa conexão vale para redes pequenas em tarefas fáceis, e no MNIST ela vale (0,8 p.p.). Além disso, usamos Adam, que segundo Altıntaş et al. (2023) prejudica a conectividade linear. O limiar foi fixado antes, então a decisão é "não confirmada".
- **Por que "não confirmada", e não "refutada"?** Um teste nunca prova uma hipótese. Com o intervalo de confiança, verificamos se os dados cumprem o critério fixado antes. "Não confirmada" quer dizer que o critério não foi atingido neste experimento, e não que a hipótese seja falsa em geral: a própria H2 se confirmou no MNIST. Pela visão de Popper, uma hipótese pode ser refutada, mas nunca confirmada de forma definitiva; "confirmada", aqui, quer dizer que os dados não a contradisseram dentro do critério.
- **Como se decide cada hipótese?** Por um intervalo de confiança de 95% por bootstrap sobre dez pares, com critérios fixados antes dos experimentos. Chamamos de conectados os modelos com barreira de erro abaixo de 2 pontos percentuais.
- **Com 4 p.p. de limiar, a H2 passaria. Os 2 p.p. não são arbitrários?** São uma escolha do grupo, e por isso foram fixados antes dos experimentos, e não depois de ver o resultado. Eles valem umas oito vezes o desvio-padrão da acurácia entre os nossos modelos de C1 (0,25 p.p.). Frankle et al. (2020) falam em barreira de erro "aproximadamente zero", sem número fixo. Mostramos as duas medidas, a barreira de perda e a de erro, para quem quiser usar outro limiar.
- **Por que um MLP e não uma CNN?** O MLP é o caso em que a simetria de permutação aparece sem BatchNorm nem conexões residuais, que exigiriam correções na interpolação. Treina em 17 s no Colab, o que permite dez pares por condição. Numa ResNet no CIFAR-10, o treino custa muito mais, o alinhamento precisa tratar as conexões residuais e o BatchNorm exige recalcular estatísticas em cada ponto do caminho.
- **Um MLP não é pouco relevante?** Os números não se transferem para redes maiores, e isso está nas limitações. Mas a simetria é a mesma em qualquer rede com neurônios ou canais intercambiáveis, e a camada *feed-forward* de cada bloco de um Transformer é um MLP com a mesma simetria de permutação.
- **Alguém já fez isso com MLP?** Sim, no aprendizado federado: PFNM (Yurochkin et al., 2019) e FedMA (Wang et al., 2020) casam os neurônios de MLPs e CNNs antes de juntar. A nossa diferença é o protocolo controlado: as sementes separadas, quatro condições e a comparação com o comitê, com intervalo de confiança.
- **Por que um MLP sem BatchNorm?** Com BatchNorm, o modelo interpolado precisa recalcular as estatísticas das camadas, o que acrescentaria uma variável.
- **Por que o Fashion-MNIST?** É mais difícil que o MNIST, onde um MLP passa de 98% e sobra pouca margem, e ainda cabe inteiro na GPU. O MNIST entra como verificação.
- **Conectividade linear × conectividade de modo?** Conectividade de modo é existir algum caminho de perda baixa, como a curva da C4. Conectividade linear é esse caminho ser a reta, que é o que a média dos pesos precisa.
- **A ReLU tem outras simetrias?** Tem: a reescala positiva. Multiplicar os pesos de entrada de um neurônio por c > 0 e dividir os de saída por c não muda a função. O *weight matching* trata só da permutação, o que é uma limitação.
- **Qual a diferença para o SWA?** O SWA faz a média de pontos de uma mesma trajetória de treino, que já estão na mesma região. Nós fazemos a média entre trajetórias independentes.
- **Por que o comitê ganha?** Modelos de inicializações diferentes erram em exemplos diferentes (Fort et al., 2019). A média das saídas aproveita essa diversidade.
- **Por que a perda do modelo médio alinhado é menor que a dos originais (0,35 contra 0,46)?** Uma explicação compatível com a literatura é que a média deixa as probabilidades de saída menos extremas, o que reduz a entropia cruzada sem mudar os acertos. Não testamos essa explicação; é uma hipótese.
- **Se o alinhamento funciona, por que os pesos continuam diferentes?** Ito et al. (2025) mostram que o *weight matching* quase não reduz a distância entre os pesos. Ele alinha as direções principais (os vetores singulares de maior valor) de cada camada.

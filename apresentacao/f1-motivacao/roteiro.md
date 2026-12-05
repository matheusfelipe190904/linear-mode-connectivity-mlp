# Roteiro da F1: introdução, motivação, trabalhos semelhantes, pergunta e hipóteses

Apresentador: Yago Coqueiro · 6 minutos · cerca de 790 palavras (130 palavras por minuto).

O texto de cada slide abaixo vai para as notas do apresentador no `.pptx`: o `build_pptx.js` lê este arquivo. Não é para decorar. Use como guia e fale com as suas palavras. Os tempos são o ponto em que o slide deve terminar.

<!-- O build usa os títulos "## Slide N"; mantenha esse formato. -->

## Slide 1 · Capa (até 0:15)

Boa tarde. Somos o grupo da média de pesos. A nossa pergunta cabe numa frase: se treinarmos a mesma rede duas vezes, dá para juntar as duas tirando a média dos pesos?

## Slide 2 · Treine a mesma rede duas vezes (até 0:55)

Pegamos um MLP com três camadas ocultas de 512 neurônios e treinamos no Fashion-MNIST duas vezes. Mudamos só a semente aleatória. A primeira rede acerta 89,4% do teste e a segunda, 89,0%. Nos 20 modelos que treinamos, a acurácia varia menos de um ponto. Ou seja, as duas redes são igualmente boas, mas os pesos são completamente diferentes. No mapa, A e B são dois vales. A pergunta é: o que existe entre eles? Se andarmos em linha reta, o meio do caminho, que é a média dos pesos, também é um modelo bom?

## Slide 3 · Por que isso importa (até 1:45)

Isso tem uso prático. Hoje, para aproveitar dois modelos, a saída padrão é o comitê: rodamos os dois e tiramos a média das respostas. Funciona bem, mas custa duas inferências. Se a média dos pesos funcionasse, teríamos um único modelo com o custo de um. E essa ideia já é usada fora da sala de aula. No aprendizado federado, o servidor faz a média dos pesos de modelos treinados em celulares diferentes; é o FedAvg, de McMahan e colegas. E nas *model soups*, a média de vários ajustes finos de um mesmo modelo pré-treinado melhora a acurácia sem custo extra.

## Slide 4 · Por que a média pode falhar (até 2:35)

Mas há um problema. Dentro de uma camada, a ordem dos neurônios não importa. Se eu trocar dois neurônios de lugar, junto com os pesos que entram e saem deles, a rede calcula exatamente a mesma função. É o que o livro do Bishop chama de simetria no espaço de pesos. Com 512 neurônios, são 512 fatorial ordenações equivalentes por camada, um número com 1.167 dígitos. Então a rede B pode ter aprendido os mesmos detectores da rede A, só que em outra ordem. A média posição a posição mistura neurônios que fazem coisas diferentes, e o resultado são neurônios "borrados".

## Slide 5 · O que a literatura já mostrou (até 3:50)

Isso não é novo, e a literatura já respondeu várias partes da pergunta. Em 2017, o próprio artigo do FedAvg mostrou que a média de dois MLPs no MNIST é ruim quando as inicializações são diferentes e boa quando partem do mesmo ponto. Em 2018, Garipov e Draxler mostraram que entre duas soluções existe um caminho curvo de perda baixa; o problema é só a reta. Em 2020, Frankle mostrou que redes pequenas que partem da mesma inicialização ficam conectadas em linha reta, mesmo com ordens de dados diferentes. Em 2022, Entezari conjecturou que, levando em conta as permutações, quase toda barreira some. E em 2023, o Git Re-Basin, de Ainsworth e colegas, propôs o *weight matching*: reordenar os neurônios de B para combinarem com os de A antes da média. Isso deu barreira praticamente zero, e o efeito cresce com a largura da rede. Trabalhos de 2023 a 2025 explicam a barreira que sobra e levam a ideia até Transformers.

## Slide 6 · Lacuna e contribuição (até 4:20)

O que falta é juntar tudo. Esses resultados vêm de arquiteturas, dados e otimizadores diferentes. Nós refazemos as quatro situações num único protocolo controlado, separamos as duas sementes, a da inicialização e a da ordem dos dados, e comparamos a média com o comitê. Tudo com intervalo de confiança sobre dez pares por condição. É uma replicação controlada, não um resultado novo.

## Slide 7 · Pergunta central (até 5:10)

Então a nossa pergunta central é: dois modelos treinados com sementes diferentes podem ser combinados pela média dos pesos sem perder desempenho? Para responder, medimos a perda ao longo da reta entre A e B. A barreira é o quanto a perda sobe acima da linha que liga as perdas dos extremos. Barreira zero quer dizer que a média funciona. Dividimos a pergunta em seis: se há barreira com inicializações diferentes, se ela some com a mesma inicialização, se o alinhamento a reduz, se a média alcança o comitê, como a largura influi e se existe um caminho curvo.

## Slide 8 · Hipóteses (até 6:00)

As hipóteses foram registradas antes dos experimentos, a partir da literatura. Esperamos barreira com inicializações diferentes, H1; nenhuma barreira com a mesma inicialização, H2; que o alinhamento reduza a barreira, H3, mas que o comitê continue melhor, H4; e que exista uma curva de perda baixa, H5. Cada uma tem um critério de decisão fixo: intervalo de confiança de 95% por bootstrap, e chamamos de conectados os modelos com barreira de erro abaixo de 2 pontos percentuais. Agora o Matheus mostra como testamos isso.

## Perguntas prováveis

- **Por que um MLP sem BatchNorm?** Com BatchNorm, o modelo interpolado precisa recalcular as estatísticas das camadas, o que acrescentaria uma variável. O MLP é o caso em que o Git Re-Basin funciona melhor e treina em 17 s no Colab.
- **Por que o Fashion-MNIST?** É um passo acima do MNIST em dificuldade, cabe inteiro na GPU e é o caso clássico da literatura. O MNIST entra como verificação.
- **Conectividade linear × conectividade de modo?** Conectividade de modo é existir algum caminho de perda baixa, como a curva da C4. Conectividade linear é esse caminho ser a reta, que é o que a média dos pesos precisa.
- **Por que 2 pontos percentuais?** É um limiar do grupo, definido antes dos experimentos. Frankle et al. (2020) chamam de conectados os pares com barreira de erro "aproximadamente zero", e os 2 p.p. são a nossa tolerância prática para isso: são umas oito vezes o desvio-padrão da acurácia entre os nossos modelos de C1 (0,25 p.p.). A métrica principal é a barreira de perda; os 2 p.p. só classificam.
- **A ReLU tem outras simetrias?** Tem: a reescala positiva. Multiplicar os pesos de entrada de um neurônio por c > 0 e dividir os de saída por c não muda a função. O *weight matching* trata só da permutação, o que é uma limitação.
- **Qual a diferença para o SWA?** O SWA faz a média de pontos de uma mesma trajetória de treino, que já estão no mesmo vale. Nós fazemos a média entre trajetórias independentes.
- **O otimizador influi?** Sim. Altıntaş et al. (2023) relatam que o Adam prejudica a conectividade linear mais que o SGD. Usamos Adam em todas as condições, o que está nas limitações e nos trabalhos futuros.
- **Por que o comitê deve ganhar?** Modelos de inicializações diferentes erram em exemplos diferentes (Fort et al., 2019). A média das saídas aproveita essa diversidade, e a média dos pesos tende a destruí-la.
- **Se o alinhamento funciona, por que os pesos continuam diferentes?** Ito et al. (2025) mostram que o *weight matching* quase não reduz a distância entre os pesos. Ele alinha as direções principais (os vetores singulares de maior valor) de cada camada.

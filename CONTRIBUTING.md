# Como trabalhar neste repositório

## Fluxo

1. Cada frente trabalha no seu ramo: `f1-motivacao`, `f2-treinamento`, `f3-interpolacao`, `f4-alinhamento`, `f5-analise`.
2. Commits pequenos, com mensagem curta no imperativo ("Implementa a barreira", "Corrige a permutação dos vieses").
3. Antes de abrir o PR, rode `pytest -rs`: os testes da sua frente precisam passar (e não só aparecer como PENDENTE), e os comuns continuar passando.
4. Abra o PR para o `main` e peça para alguém da frente seguinte revisar (F2 → F3, F3 → F4, F4 → F5). O merge é por *squash*.

## Regras

- `src/config.py` é o pré-registro: não mude sem combinar no grupo.
- Não mude a assinatura das funções dos esqueletos, porque outras frentes dependem delas. Funções auxiliares novas são livres.
- A lógica fica em `src/`; os notebooks só chamam as funções.
- Cada notebook tem um dono (tabela do README) e só ele edita, para evitar conflitos em `.ipynb`.
- Checkpoints, dados e arquivos `.pt` nunca entram no Git (o `.gitignore` já bloqueia). Eles ficam na pasta do Drive.

## Colab e Git

- A primeira célula de cada notebook clona o repositório e faz `git pull` no ramo da variável `RAMO`. Para testar código que ainda está só no seu ramo, troque `RAMO` antes de rodar.
- Para salvar um notebook no GitHub direto do Colab: *Arquivo → Salvar uma cópia no GitHub*, escolhendo o repositório e o seu ramo.
- Para editar `src/`, use o seu editor local ou o editor web do GitHub (aperte `.` na página do repositório).

## Pasta do Drive

A pasta `media-de-pesos-mlp` fica dentro da pasta `Trabalho`, compartilhada pelo André com o grupo como editores. Cada integrante cria uma vez um atalho dela em "Meu Drive": abra `Trabalho`, clique com o botão direito em `media-de-pesos-mlp` → *Organizar → Adicionar atalho* → *Meu Drive*. O atalho precisa ficar na raiz de "Meu Drive" e com esse nome, porque os notebooks usam o caminho `/content/drive/MyDrive/media-de-pesos-mlp`.

A pasta já tem os 114 checkpoints da F2 e as tabelas dos modelos:

- `checkpoints/`: Fashion-MNIST C1 (20), C2 (20), P5 (24) e C4 (10 pontos de controle); MNIST C1 (20) e C2 (20).
- `resultados/tabelas/`: `modelos_<dataset>_<condicao>.csv` (Tabela 1).

**Não treinem modelos de novo.** O treino é retomável e pula o que já existe na pasta.

## Dependências entre as frentes

F2 (checkpoints) → F3 (C1, C2 e comitê) → F4 (C3 e P5, usando `avaliar_par` da F3) → F5 (tabelas e figuras). A curva de Bézier (C4, `src/curvas.py`) usa os checkpoints de C1 e a função `barreira` da F3.

Ninguém precisa esperar para começar: os testes e a primeira seção dos notebooks 02 e 03 usam modelos aleatórios, sem checkpoints.

## Checklists por frente

Copiem cada bloco para uma issue e atribuam ao responsável.

### F1 · Revisão e motivação

- [ ] Procurar trabalhos recentes com a mesma proposta (seção 3.3 da proposta)
- [ ] Escrever Pergunta de Pesquisa e Motivação no README
- [ ] Slides de Pergunta de Pesquisa e Motivação

### F2 · Treinamento

- [ ] `treinar_modelo` e `treinar_condicao`, com `tests/test_treino.py` passando
- [ ] Piloto: tempo e acurácia de validação de um modelo
- [ ] C1 e C2 (40 modelos) no Drive, com `modelos_fashion_mnist_C1.csv` e `..._C2.csv`
- [ ] P5 (24 modelos), com `modelos_fashion_mnist_P5.csv`
- [ ] MNIST: C1 e C2 (40 modelos, seção 6 do notebook 01)
- [ ] Curva de Bézier (C4): `treinar_curvas` e `avaliar_curvas` no Fashion-MNIST e no MNIST (notebook 05)

### F3 · Interpolação e comitê

- [ ] `interpolar`, `curva`, `barreira`, `comite` e `avaliar_par`, com `tests/test_interpolacao.py` passando
- [ ] `calcular_condicao` para C1 e C2
- [ ] `calcular_comite`
- [ ] O mesmo para o MNIST (`dados_mnist = carregar_dados(config.DATASET_VERIFICACAO, dispositivo)`)

### F4 · Alinhamento

- [ ] `aplicar_permutacao`, `verificar_equivalencia`, `weight_matching` e `alinhar_b_em_a`, com `tests/test_alinhamento.py` passando
- [ ] C3: `calcular_condicao("C3", dados, transformar_b=alinhar_b_em_a)`
- [ ] `calcular_largura` (P5)
- [ ] C3 também no MNIST

### F5 · Análise e integração

- [ ] `ic_bootstrap` e as diferenças pareada e independente, com `tests/test_analise.py` passando
- [ ] Tabelas 1 a 3 (com H5 quando houver a C4) e Figuras 1 a 3 (com a C4 na Figura 1)
- [ ] As mesmas tabelas e a Figura 1 para o MNIST
- [ ] README final (cinco seções e resumo do passo 10) e `00_visao_geral.ipynb`
- [ ] Copiar tabelas e figuras finais para `resultados/`

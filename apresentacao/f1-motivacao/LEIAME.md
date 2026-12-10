# Slides da F1: motivação e pergunta de pesquisa

São 6 slides de conteúdo (6 minutos) no padrão INF/UFG, na ordem do formato Neuromatch: primeiro a pergunta, depois a literatura e as hipóteses.

1. Treine a mesma rede duas vezes: tarefa, rede, semente e o fenômeno
2. Pergunta central: comitê × média dos pesos
3. Por que a média pode falhar: simetria de permutação
4. O que a literatura já mostrou: McMahan 2017, Garipov 2018, Frankle 2020, Entezari 2022 e Ainsworth 2023
5. Lacuna e contribuição
6. Perguntas específicas e hipóteses

A versão final está no deck do grupo, no Google Slides. A capa, o sumário e o divisor "Motivação e pergunta de pesquisa" são do deck do grupo, e o `.pptx` traz só os slides de conteúdo. O `.pptx` não fica no git: gere de novo quando precisar.

**Para gerar** (depois de mudar o texto, as figuras ou o roteiro):

```bash
cd apresentacao/f1-motivacao
npm install                       # uma vez (pptxgenjs)
python assets.py                  # fundo do tema, figuras e números
node build_pptx.js [saida.pptx]   # padrão: build/f1-motivacao.pptx
```

**Para trocar no Google Slides do grupo:** apague os slides antigos da F1, que ficam depois do divisor "Motivação e pergunta de pesquisa". Depois, em *Arquivo → Importar slides → Fazer upload*, escolha o `.pptx`, marque os 6 slides e deixe **"Manter tema original"** ligado. As notas do apresentador vêm junto.

| Arquivo | O que tem |
| --- | --- |
| `roteiro.md` | Fala de cada slide (vira a nota do apresentador) e as perguntas prováveis da banca |
| `assets.py` | Fundo e logo do tema (`lib/`), figuras esquemáticas e os números de `dados/` |
| `build_pptx.js` | Layouts do tema e conteúdo de cada slide |
| `apply_theme.js` | Grava as cores do tema INF/UFG no `.pptx` |
| `dados/modelos_fashion_mnist_C1.csv` | Cópia da tabela da F2 (Drive do grupo, 01/12), de onde saem as acurácias do slide 1 |

As figuras de paisagem e de permutação são **esquemas ilustrativos**, e não resultados. Os resultados estão nos slides da F5.

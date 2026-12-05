# Slides da F1: introdução, motivação, trabalhos semelhantes, pergunta e hipóteses

São 8 slides (6 minutos) no padrão INF/UFG, o mesmo tema do seminário de PDSI. O arquivo pronto é [`f1-motivacao.pptx`](f1-motivacao.pptx).

**Para colocar no Google Slides do grupo:** no deck compartilhado, abra *Arquivo → Importar slides → Fazer upload*, escolha o `.pptx`, marque todos os slides e deixe **"Manter tema original"** ligado. As notas do apresentador vêm junto.

**Para gerar de novo** (depois de mudar o texto, as figuras ou o roteiro):

```bash
cd apresentacao/f1-motivacao
npm install          # uma vez (pptxgenjs)
python assets.py     # fundos do tema, figuras e números
node build_pptx.js   # gera f1-motivacao.pptx
```

| Arquivo | O que tem |
| --- | --- |
| `roteiro.md` | Fala de cada slide (vira a nota do apresentador) e as perguntas prováveis da banca |
| `assets.py` | Fundos e logos do tema (`lib/`), figuras esquemáticas e os números de `dados/` |
| `build_pptx.js` | Layouts do tema e conteúdo de cada slide |
| `apply_theme.js` | Grava as cores do tema INF/UFG no `.pptx` |
| `dados/modelos_fashion_mnist_C1.csv` | Cópia da tabela da F2 (Drive do grupo, 01/12), de onde saem as acurácias do slide 2 |

As figuras de paisagem e de barreira são **esquemas ilustrativos**, e não resultados. Os resultados entram nos slides da F5.

// Slides da F1 (Yago Coqueiro): fenômeno, pergunta, por que a média falha, literatura, lacuna,
// perguntas específicas e hipóteses. Só os slides de conteúdo: a capa, o sumário e o divisor
// "Motivação e pergunta de pesquisa" já estão no deck do grupo (Google Slides).
// Mesma identidade visual do deck (tema INF/UFG). Os números vêm de build/deck_data.json
// (assets.py) e as notas do apresentador, de roteiro.md.
//
// Uso (desta pasta):
//   npm install                    # uma vez (pptxgenjs)
//   python assets.py
//   node build_pptx.js [saida.pptx] # padrão: build/f1-motivacao.pptx
"use strict";
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const HERE = __dirname;
const BUILD = path.join(HERE, "build");
const OUT = path.resolve(process.argv[2] || path.join(BUILD, "f1-motivacao.pptx"));
const D = JSON.parse(fs.readFileSync(path.join(BUILD, "deck_data.json"), "utf8"));
const asset = (f) => path.join(BUILD, f);

// Notas: cada "## Slide N" do roteiro; "## Abertura" vai antes do slide 1 e
// "## Perguntas prováveis", depois do último.
const ROTEIRO = fs.readFileSync(path.join(HERE, "roteiro.md"), "utf8");
const secoes = {};
ROTEIRO.split(/^## /m).slice(1).forEach((bloco) => {
	const [cab, ...resto] = bloco.split("\n");
	const m = cab.match(/^Slide (\d+)/);
	secoes[m ? Number(m[1]) : cab.split(" ")[0]] = {
		cab: cab.trim(), texto: resto.join("\n").trim().replace(/\*\*/g, "").replace(/\*/g, ""),
	};
});
const nota = (n) => `${secoes[n].cab}\n\n${secoes[n].texto}`;

const THEME = {
	name: "UFG INF0412",
	headFontFace: "Calibri",
	bodyFontFace: "Calibri",
	colors: {
		dk1: "212121", lt1: "FFFFFF", dk2: "005CA1", lt2: "F4F4F4",
		accent1: "0072B9", accent2: "C76E00", accent3: "5B8D08", accent4: "FF9800",
		accent5: "005CA1", accent6: "969696", hlink: "0072B9", folHlink: "8E24AA",
	},
};
const HEX = { gray: "212121", muted: "6B6B6B", sep: "969696" };

const pct = (v, d = 1) => (100 * v).toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d }) + "%";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Média de pesos entre redes treinadas com sementes diferentes: motivação e pergunta de pesquisa";
pres.subject = "INF0412 – Aprendizado de Máquina Supervisionado";
pres.author = "Yago Coqueiro";
const C = pres.SchemeColor;

const W = 10, H = 5.625, M = 0.625, RIGHT = 8.51, CW = RIGHT - M;
const INF_ASPECT = 171 / 185;
const numero = (cor) => ({ x: W - 1.3, y: H - 0.36, w: 1.12, h: 0.28, fontSize: 12, bold: true, align: "right", color: cor });

pres.defineSlideMaster({
	title: "CONTEUDO",
	background: { path: asset("vertical_bg.png") },
	objects: [
		{ image: { path: asset("INF-compact-white.png"), x: 9.15, y: 1.07, w: 0.625, h: 0.625 * INF_ASPECT } },
		{ placeholder: { options: { name: "title", type: "title", x: M, y: 0.27, w: CW, h: 0.62, fontSize: 27,
			bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
	],
	slideNumber: numero(C.text1),
});
pres.defineSlideMaster({
	title: "DESTAQUE_AZUL",
	background: { color: C.accent1 },
	objects: [
		{ placeholder: { options: { name: "title", type: "title", x: M, y: 0.27, w: W - 2 * M, h: 0.62, fontSize: 27,
			bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
	],
	slideNumber: numero(C.background1),
});

// ------------------------------------------------------------------ componentes do tema
const t = (s, o = {}) => ({ text: s, options: { ...o } });
const b = (s, o = {}) => ({ text: s, options: { bold: true, ...o } });

function block(slide, { x = M, y, w = CW, h, title, body, kind = "block", size = 14 }) {
	const bar = { block: C.accent1, alert: C.accent2, example: C.accent3 }[kind];
	slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { type: "none" }, objectName: "Bloco fundo" });
	slide.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.088, h, fill: { color: bar }, line: { type: "none" }, objectName: "Bloco barra" });
	const runs = [];
	if (title) runs.push(b(title, { color: bar, breakLine: true }));
	for (const r of body) runs.push(r);
	slide.addText(runs, { x: x + 0.29, y, w: w - 0.45, h, fontSize: size, color: C.text1, valign: "middle", margin: 0,
		paraSpaceAfter: 2, isTextBox: true, objectName: title || "Bloco" });
}

function table(slide, { x = M, y, colW, header, rows, fontSize = 13.5, rowH }) {
	const none = { type: "none" };
	const thick = { type: "solid", pt: 1.25, color: HEX.gray };
	const thin = { type: "solid", pt: 0.75, color: HEX.gray };
	// fontFace explícito: na importação, o Google Slides troca a fonte do tema por Arial nas tabelas.
	const cell = (content, opts) => ({ text: content, options: { margin: [3, 6, 3, 6], valign: "middle", fontSize,
		fontFace: THEME.bodyFontFace, color: C.text1, ...opts } });
	const out = [header.map((h) => cell(h, { bold: true, border: [thick, none, thin, none] }))];
	rows.forEach((r, i) => {
		const last = i === rows.length - 1;
		out.push(r.map((c) => cell(c, { fill: { color: i % 2 ? C.background2 : C.background1 }, border: [none, none, last ? thick : none, none] })));
	});
	slide.addTable(out, { x, y, w: colW.reduce((a, v) => a + v, 0), colW, rowH, autoPage: false, objectName: "Tabela" });
}

function figura(slide, arquivo, { x, y, w, aspecto, alt }) {
	slide.addImage({ path: asset(arquivo), x, y, w, h: w / aspecto, altText: alt, objectName: alt });
}

const secao = "Motivação e pergunta de pesquisa";
pres.addSection({ title: secao });
const novo = (master = "CONTEUDO") => pres.addSlide({ masterName: master, sectionTitle: secao });

// ------------------------------------------------------------------ 1. o fenômeno
{
	const s = novo();
	s.addText("Treine a mesma rede duas vezes", { placeholder: "title" });
	const ctx = [
		["Tarefa", "classificar imagens 28 × 28 de roupas em 10 classes (Fashion-MNIST)"],
		["Rede", "MLP: 784 pixels → 3 camadas ocultas de 512 neurônios → 10 classes"],
		["Sementes", "números que fixam os sorteios do treino: os pesos iniciais e a ordem das imagens"],
	];
	s.addText(ctx.flatMap(([k, v], i) => [b(`${k}: `, { color: C.accent1 }), t(v, { breakLine: i < ctx.length - 1 })]),
		{ x: M, y: 0.98, w: CW, h: 0.82, fontSize: 13.5, color: C.text1, margin: 0, paraSpaceAfter: 2, valign: "top",
			isTextBox: true, objectName: "Contexto" });
	figura(s, "fig_paisagem.png", { x: M, y: 1.92, w: 4.35, aspecto: D.fig_paisagem_aspecto,
		alt: "Esquema: dois mínimos A e B no espaço de pesos, a reta entre eles e o modelo médio no meio" });
	const [ma, mb] = D.c1.par0;
	const stats = [
		[pct(ma.acc), "rede A", C.accent1],
		[pct(mb.acc), "rede B, com outras sementes", C.accent1],
		[`${Math.round(D.parametros / 1000)} mil`, "pesos por rede, diferentes em A e B", C.accent2],
	];
	const xs = 5.25, ws = RIGHT - xs;
	stats.forEach(([num, lab, cor], i) => {
		const y = 1.95 + i * 0.95;
		s.addText(num, { x: xs, y, w: ws, h: 0.5, fontSize: 30, bold: true, align: "center", valign: "middle",
			color: cor, margin: 0, isTextBox: true, objectName: `Número ${i + 1}` });
		s.addText(lab, { x: xs, y: y + 0.5, w: ws, h: 0.3, fontSize: 13, align: "center", color: C.text1, margin: 0,
			isTextBox: true, objectName: `Rótulo ${i + 1}` });
	});
	s.addText(`Acurácia de teste. Nos ${D.c1.n} modelos treinados assim: ${pct(D.c1.acc_min)} a ${pct(D.c1.acc_max)}.`,
		{ x: xs, y: 4.85, w: ws, h: 0.3, fontSize: 11, color: HEX.muted, align: "center", margin: 0, isTextBox: true, objectName: "Fonte" });
	s.addNotes(`${nota("Abertura")}\n\n${nota(1)}`);
}

// ------------------------------------------------------------------ 2. pergunta central
{
	const s = novo();
	s.addText("Pergunta central", { placeholder: "title" });
	block(s, { y: 0.98, h: 0.78, size: 16, body: [
		b("Dois modelos treinados com sementes diferentes podem ser combinados pela média dos pesos sem perder desempenho?"),
	] });
	s.addText("Duas formas de juntar A e B", { x: M, y: 1.9, w: CW, h: 0.3, fontSize: 14, bold: true, color: C.text1,
		margin: 0, isTextBox: true, objectName: "Duas formas" });
	const card = (x, titulo, linhas, custo, cor, pergunta) => {
		const w = (CW - 0.3) / 2;
		s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.27, w, h: 1.68, rectRadius: 0.08, fill: { color: C.background2 },
			line: { type: "none" }, objectName: `Cartão ${titulo}` });
		s.addText(titulo, { x: x + 0.25, y: 2.36, w: w - 1.5, h: 0.4, fontSize: 18, bold: true, color: cor, margin: 0,
			isTextBox: true, objectName: `${titulo} título` });
		s.addText(custo, { x: x + w - 1.3, y: 2.3, w: 1.1, h: 0.6, fontSize: 34, bold: true, align: "right", color: cor,
			margin: 0, isTextBox: true, objectName: `${titulo} custo` });
		s.addText(linhas.map((l, i) => t(l, { bullet: { indent: 16 }, breakLine: i < linhas.length - 1 })),
			{ x: x + 0.25, y: 2.85, w: w - 0.45, h: 0.75, fontSize: 13.5, color: C.text1, margin: 0, paraSpaceAfter: 3,
				valign: "top", isTextBox: true, objectName: `${titulo} texto` });
		if (pergunta) s.addText(pergunta, { x: x + 0.25, y: 3.55, w: w - 0.45, h: 0.32, fontSize: 14, bold: true, color: cor,
			margin: 0, isTextBox: true, objectName: `${titulo} pergunta` });
	};
	card(M, "Comitê", ["roda A e B e tira a média das probabilidades de saída",
		"duas redes a cada previsão (Bishop, §9.6)"], "2×", C.accent1);
	card(M + (CW + 0.3) / 2, "Média dos pesos", ["θ = ½ (θA + θB): uma rede só",
		"o custo de um modelo a cada previsão"], "1×", C.accent2, "Mas funciona?");
	block(s, { y: 4.12, h: 0.75, size: 13, title: "A média dos pesos já é usada na prática", body: [
		b("Aprendizado federado: "), t("o servidor faz a média dos pesos dos clientes (FedAvg; McMahan et al., 2017). "),
		b("Model soups: "), t("média de ajustes de um mesmo pré-treino (Wortsman et al., 2022)."),
	] });
	s.addNotes(nota(2));
}

// ------------------------------------------------------------------ 3. por que pode falhar
{
	const s = novo();
	s.addText("Por que a média pode falhar", { placeholder: "title" });
	figura(s, "fig_permutacao.png", { x: M + 0.3, y: 1.0, w: CW - 0.6, aspecto: D.fig_permutacao_aspecto,
		alt: "Rede A e rede B com os mesmos neurônios em outra ordem; a média posição a posição mistura os neurônios" });
	s.addText([b("512! ≈ 10"), b("1166", { superscript: true })], { x: M, y: 3.35, w: 3.1, h: 0.75, fontSize: 36,
		color: C.accent2, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Número de ordenações" });
	s.addText("ordenações equivalentes de cada camada oculta (Bishop, §6.2.4)", { x: M, y: 4.12, w: 3.1, h: 0.62,
		fontSize: 13, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: "Rótulo ordenações" });
	block(s, { x: 4.0, y: 3.35, w: RIGHT - 4.0, h: 1.4, size: 14, title: "Já se via em 2017", body: [
		t("No artigo do FedAvg, a média de dois MLPs no MNIST é ruim com "), b("inicializações diferentes"),
		t(" e boa quando os dois partem do "), b("mesmo ponto"), t(" (McMahan et al., 2017, Fig. 1)."),
	] });
	s.addNotes(nota(3));
}

// ------------------------------------------------------------------ 4. literatura
{
	const s = novo();
	s.addText("O que a literatura já mostrou", { placeholder: "title" });
	const marcos = [
		["2017", "McMahan et al.", "média ruim com inicializações diferentes, boa com a mesma", "inicializações diferentes × iguais", C.accent2],
		["2018", "Garipov et al.", "entre dois mínimos existe uma curva de perda baixa", "caminho curvo", C.accent3],
		["2020", "Frankle et al.", "redes pequenas, mesma inicialização: a média funciona mesmo com ordens de dados diferentes", "mesma inicialização", C.accent2],
		["2022", "Entezari et al.", "conjectura: reordenando os neurônios, a média passa a funcionar", "alinhamento", C.accent1],
		["2023", "Ainsworth et al.", "Git Re-Basin: reordena os neurônios de B antes da média; funciona melhor em redes largas", "alinhamento e largura", C.accent1],
	];
	const yl = 2.95, x0 = 1.45, x1 = 7.7, passo = (x1 - x0) / (marcos.length - 1), bw = 2.2;
	s.addShape(pres.shapes.LINE, { x: M, y: yl, w: CW, h: 0, line: { color: HEX.sep, width: 2 }, objectName: "Linha do tempo" });
	marcos.forEach(([ano, quem, oque, cond, cor], i) => {
		const xc = x0 + i * passo, acima = i % 2 === 0;
		s.addShape(pres.shapes.OVAL, { x: xc - 0.09, y: yl - 0.09, w: 0.18, h: 0.18, fill: { color: cor }, line: { color: "FFFFFF", width: 1.5 },
			objectName: `Marco ${ano}` });
		s.addShape(pres.shapes.LINE, { x: xc, y: acima ? yl - 0.32 : yl + 0.09, w: 0, h: 0.23, line: { color: cor, width: 1.25 },
			objectName: `Haste ${ano}` });
		const y = acima ? 1.0 : yl + 0.36, h = 1.6;
		s.addText([b(`${ano} · `, { color: cor }), b(quem, { breakLine: true }), t(oque, { breakLine: true }), b(`→ ${cond}`, { color: cor })],
			{ x: xc - bw / 2, y, w: bw, h, fontSize: 12.5, color: C.text1, align: "center", valign: acima ? "bottom" : "top",
				margin: 0, paraSpaceAfter: 2, isTextBox: true, objectName: `${ano} ${quem}` });
	});
	s.addText("Cor = o que o trabalho embasa no nosso estudo. Depois: REPAIR (Jordan et al., 2023) e trabalhos de 2024–25 "
		+ "explicam o que sobra depois do alinhamento e estendem a ideia a Transformers.",
		{ x: M, y: 4.88, w: CW, h: 0.4, fontSize: 11, color: HEX.muted, margin: 0, isTextBox: true, objectName: "Legenda" });
	s.addNotes(nota(4));
}

// ------------------------------------------------------------------ 5. lacuna
{
	const s = novo("DESTAQUE_AZUL");
	s.addText("Lacuna e contribuição", { placeholder: "title" });
	s.addText("Cada peça já foi estudada, mas com arquiteturas, dados e otimizadores diferentes. Nós juntamos tudo num só protocolo:",
		{ x: M, y: 1.05, w: W - 2 * M, h: 0.62, fontSize: 16, color: C.background1, margin: 0, isTextBox: true, objectName: "Lacuna" });
	const itens = [
		["4 condições", "mesmo MLP, mesmos hiperparâmetros, mesma avaliação"],
		["2 sementes", "inicialização e ordem dos dados separadas"],
		["1 comparação", "média dos pesos × comitê, nos mesmos pares"],
		["10 pares", "IC de 95% por bootstrap, critérios fixados antes"],
	];
	const colw = (W - 2 * M) / 4;
	itens.forEach(([num, lab], i) => {
		const x = M + i * colw;
		s.addText(num, { x, y: 1.95, w: colw, h: 0.8, fontSize: 23, bold: true, align: "center", valign: "middle",
			color: C.background1, margin: 0, isTextBox: true, objectName: `Item ${i + 1}` });
		s.addText(lab, { x: x + 0.12, y: 2.8, w: colw - 0.24, h: 0.9, fontSize: 14, align: "center", valign: "top",
			color: C.background1, margin: 0, isTextBox: true, objectName: `Rótulo ${i + 1}` });
		if (i) s.addShape(pres.shapes.LINE, { x, y: 2.0, w: 0, h: 1.5, line: { color: "CFE3F2", width: 1 }, objectName: "Separador" });
	});
	s.addText([b("Replicação controlada, não um resultado novo. "),
		t("O mais próximo, Altıntaş et al. (2023), separa fatores da conectividade linear, mas não estuda alinhamento, curvas nem comitês.")],
		{ x: M, y: 4.05, w: W - 2 * M, h: 0.8, fontSize: 14, color: C.background1, margin: 0, isTextBox: true, objectName: "Posicionamento" });
	s.addNotes(nota(5));
}

// ------------------------------------------------------------------ 6. perguntas e hipóteses
{
	const s = novo();
	s.addText("Perguntas específicas e hipóteses", { placeholder: "title" });
	const id = (p, h) => [b(p, { color: C.accent1 }), ...(h ? [t(" · "), b(h)] : [])];
	table(s, { y: 0.98, colW: [0.85, 3.6, 3.435], fontSize: 13,
		header: ["", "Pergunta", "Hipótese: o que esperávamos"], rows: [
		[id("P1", "H1"), "Inicializações diferentes: a média perde?", "Sim: o modelo médio é pior que A e B"],
		[id("P2", "H2"), "Mesma inicialização: a média funciona?", "Sim: tão bom quanto A e B"],
		[id("P3", "H3"), "Alinhar os neurônios antes da média ajuda?", "Sim: o modelo médio alinhado perde menos"],
		[id("P4", "H4"), "A média alinhada alcança o comitê?", "Não: o comitê continua melhor"],
		[id("P5"), "Como a largura da rede influi?", "Exploratória, sem hipótese"],
		[id("P6", "H5"), "Há um caminho fora da reta sem essa perda?", "Sim: uma curva de perda baixa entre A e B"],
	] });
	s.addText("Hipóteses registradas antes dos experimentos.", { x: M, y: 3.2, w: CW, h: 0.26, fontSize: 11,
		color: HEX.muted, margin: 0, isTextBox: true, objectName: "Nota pré-registro" });
	block(s, { y: 4.15, h: 0.5, size: 12.5, body: [
		b("Barreira: "), t("quanto a perda sobe no meio do caminho, acima da linha entre as perdas de A e B."),
	] });
	s.addText("A seguir: Metodologia, com Matheus Felipe", { x: M, y: 4.82, w: CW, h: 0.3, fontSize: 13, bold: true,
		color: C.accent1, align: "right", margin: 0, isTextBox: true, objectName: "Próximo" });
	s.addNotes(`${nota(6)}\n\nPERGUNTAS PROVÁVEIS\n${secoes["Perguntas"].texto}`);
}

(async () => {
	fs.mkdirSync(path.dirname(OUT), { recursive: true });
	await pres.writeFile({ fileName: OUT });
	await applyTheme(OUT, THEME);
	console.log("gerado:", OUT);
})();

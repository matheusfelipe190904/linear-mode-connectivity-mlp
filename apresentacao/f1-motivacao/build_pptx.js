// Slides da F1 (Yago Coqueiro): introdução, motivação, trabalhos semelhantes, pergunta e hipóteses.
// Mesma identidade visual do seminário de PDSI (tema INF/UFG). Os números vêm de build/deck_data.json
// (assets.py) e as notas do apresentador, de roteiro.md.
//
// Uso (desta pasta):
//   npm install        # uma vez (pptxgenjs)
//   python assets.py
//   node build_pptx.js
"use strict";
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const HERE = __dirname;
const BUILD = path.join(HERE, "build");
const OUT = path.join(HERE, "f1-motivacao.pptx");
const D = JSON.parse(fs.readFileSync(path.join(BUILD, "deck_data.json"), "utf8"));
const asset = (f) => path.join(BUILD, f);

// Notas: cada "## Slide N" do roteiro; "## Perguntas prováveis" vai junto do último slide.
const ROTEIRO = fs.readFileSync(path.join(HERE, "roteiro.md"), "utf8");
const secoes = {};
ROTEIRO.split(/^## /m).slice(1).forEach((bloco) => {
	const [cab, ...resto] = bloco.split("\n");
	const m = cab.match(/^Slide (\d+)/);
	secoes[m ? Number(m[1]) : cab.trim()] = { cab: cab.trim(), texto: resto.join("\n").trim().replace(/\*\*/g, "").replace(/\*/g, "") };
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
const HEX = { blue: "0072B9", orange: "C76E00", green: "5B8D08", gray: "212121", muted: "6B6B6B", sep: "969696" };

const pct = (v, d = 1) => (100 * v).toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d }) + "%";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Média de pesos entre redes treinadas com sementes diferentes: introdução e motivação";
pres.subject = "INF0412 – Aprendizado de Máquina Supervisionado";
pres.author = "Yago Coqueiro";
const C = pres.SchemeColor;

const W = 10, H = 5.625, M = 0.625, RIGHT = 8.51, CW = RIGHT - M;
const INF_ASPECT = 171 / 185;
const numero = (cor) => ({ x: W - 1.3, y: H - 0.36, w: 1.12, h: 0.28, fontSize: 12, bold: true, align: "right", color: cor });

pres.defineSlideMaster({
	title: "CAPA",
	background: { path: asset("intro_bg.png") },
	objects: [
		{ image: { path: asset("INF-compact-white.png"), x: 0.33, y: H - 0.33 - 0.75, w: 0.75 / INF_ASPECT, h: 0.75 } },
		{ image: { path: asset("ufg_black.png"), x: 7.6, y: 4.14, w: 0.937 * 1131 / 598, h: 0.937 } },
	],
});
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
	const cell = (content, opts) => ({ text: content, options: { margin: [3, 6, 3, 6], valign: "middle", fontSize, color: C.text1, ...opts } });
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

// ------------------------------------------------------------------ 1. capa
pres.addSection({ title: "Abertura" });
{
	const s = pres.addSlide({ masterName: "CAPA", sectionTitle: "Abertura" });
	s.addText("Média de pesos entre redes treinadas com sementes diferentes", { x: 0.7, y: 0.62, w: 8.6, h: 0.95, fontSize: 28,
		bold: true, align: "center", valign: "middle", color: C.text1, margin: 0, isTextBox: true, objectName: "Título" });
	s.addText("Conectividade linear em MLPs no Fashion-MNIST", { x: 0.7, y: 1.62, w: 8.6, h: 0.36,
		fontSize: 16, bold: true, align: "center", color: C.text1, margin: 0, isTextBox: true, objectName: "Subtítulo" });
	s.addText([b("Yago Coqueiro · Matheus Felipe · André Guilherme", { breakLine: true }), b("Ivo · Luccas José")],
		{ x: 0.7, y: 2.15, w: 8.6, h: 0.72, fontSize: 17, align: "center", color: C.text1, margin: 0, paraSpaceAfter: 4,
			isTextBox: true, objectName: "Autores" });
	s.addText([t("INF0412 – Aprendizado de Máquina Supervisionado · Prof. Lucas Araujo Pereira", { breakLine: true }),
		t("Instituto de Informática · Universidade Federal de Goiás", { breakLine: true }),
		t("github.com/matheusfelipe190904/linear-mode-connectivity-mlp")],
		{ x: 0.9, y: 3.05, w: 8.2, h: 0.72, fontSize: 12.5, align: "center", color: C.text1, margin: 0, isTextBox: true, objectName: "Instituição" });
	s.addText("10 de dezembro de 2026", { x: 2.0, y: 3.9, w: 5.4, h: 0.32, fontSize: 13.5, bold: true,
		align: "center", color: C.text1, margin: 0, isTextBox: true, objectName: "Data" });
	s.addNotes(nota(1));
}

// ------------------------------------------------------------------ 2. introdução
pres.addSection({ title: "Introdução e motivação" });
{
	const s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Introdução e motivação" });
	s.addText("1. Treine a mesma rede duas vezes", { placeholder: "title" });
	figura(s, "fig_paisagem.png", { x: M, y: 0.98, w: CW, aspecto: 2368 / 895,
		alt: "Esquema: dois vales A e B; a reta entre eles passa por um morro, a curva contorna" });
	const [ma, mb] = D.c1.par0;
	const stats = [
		[pct(ma.acc), `Rede A (semente ${ma.semente_init})`, C.accent1],
		[pct(mb.acc), `Rede B (semente ${mb.semente_init})`, C.accent1],
		[`${Math.round(D.parametros / 1000)} mil`, "pesos por rede, diferentes em A e B", C.accent2],
	];
	const colw = CW / 3;
	stats.forEach(([num, lab, cor], i) => {
		const x = M + i * colw;
		s.addText(num, { x, y: 4.05, w: colw, h: 0.5, fontSize: 30, bold: true, align: "center", valign: "middle",
			color: cor, margin: 0, isTextBox: true, objectName: `Número ${i + 1}` });
		s.addText(lab, { x, y: 4.55, w: colw, h: 0.3, fontSize: 13, align: "center", color: C.text1, margin: 0,
			isTextBox: true, objectName: `Rótulo ${i + 1}` });
	});
	s.addText(`Acurácia de teste no Fashion-MNIST. Nos ${D.c1.n} modelos de C1: ${pct(D.c1.acc_min)} a ${pct(D.c1.acc_max)}.`,
		{ x: M, y: 4.93, w: CW, h: 0.26, fontSize: 11, color: HEX.muted, align: "center", margin: 0, isTextBox: true, objectName: "Fonte" });
	s.addNotes(nota(2));
}

// ------------------------------------------------------------------ 3. por que importa
{
	const s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Introdução e motivação" });
	s.addText("2. Por que isso importa", { placeholder: "title" });
	const card = (x, titulo, linhas, custo, cor, pergunta) => {
		const w = (CW - 0.3) / 2;
		s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.1, w, h: 2.05, rectRadius: 0.08, fill: { color: C.background2 },
			line: { type: "none" }, objectName: `Cartão ${titulo}` });
		s.addText(titulo, { x: x + 0.25, y: 1.22, w: w - 1.5, h: 0.4, fontSize: 18, bold: true, color: cor, margin: 0,
			isTextBox: true, objectName: `${titulo} título` });
		s.addText(custo, { x: x + w - 1.3, y: 1.15, w: 1.1, h: 0.75, fontSize: 40, bold: true, align: "right", color: cor,
			margin: 0, isTextBox: true, objectName: `${titulo} custo` });
		s.addText(linhas.map((l, i) => t(l, { bullet: { indent: 16 }, breakLine: i < linhas.length - 1 })),
			{ x: x + 0.25, y: 1.78, w: w - 0.45, h: 1.2, fontSize: 14, color: C.text1, margin: 0, paraSpaceAfter: 4,
				valign: "top", isTextBox: true, objectName: `${titulo} texto` });
		if (pergunta) s.addText(pergunta, { x: x + 0.25, y: 2.7, w: w - 0.45, h: 0.34, fontSize: 14, bold: true, color: cor,
			margin: 0, isTextBox: true, objectName: `${titulo} pergunta` });
	};
	card(M, "Comitê", ["média das saídas de A e B", "roda os dois modelos a cada previsão", "funciona bem (Bishop, §9.6)"],
		"2×", C.accent1);
	card(M + (CW + 0.3) / 2, "Média dos pesos", ["média dos pesos de A e B", "um único modelo, custo de um"],
		"1×", C.accent2, "Mas funciona?");
	s.addText("A média dos pesos já é usada na prática", { x: M, y: 3.35, w: CW, h: 0.34, fontSize: 15, bold: true,
		color: C.text1, margin: 0, isTextBox: true, objectName: "Aplicações título" });
	const apps = [
		["Aprendizado federado", "o servidor faz a média dos pesos dos clientes (FedAvg; McMahan et al., 2017)"],
		["Model soups", "média de ajustes finos de um mesmo modelo pré-treinado (Wortsman et al., 2022)"],
	];
	const aw = (CW - 0.3) / 2;
	apps.forEach(([tit, txt], i) => block(s, { x: M + i * (aw + 0.3), y: 3.8, w: aw, h: 1.05, size: 13.5, title: tit, body: [t(txt)] }));
	s.addNotes(nota(3));
}

// ------------------------------------------------------------------ 4. por que pode falhar
{
	const s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Introdução e motivação" });
	s.addText("3. Por que a média pode falhar", { placeholder: "title" });
	figura(s, "fig_permutacao.png", { x: M + 0.3, y: 1.0, w: CW - 0.6, aspecto: 2126 / 596,
		alt: "Rede A e rede B com os mesmos neurônios em outra ordem; a média posição a posição mistura os neurônios" });
	s.addText([b("512! ≈ 10"), b("1166", { superscript: true })], { x: M, y: 3.35, w: 3.1, h: 0.75, fontSize: 36,
		color: C.accent2, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Número de ordenações" });
	s.addText("ordenações equivalentes de cada camada oculta (Bishop, §6.2.4)", { x: M, y: 4.12, w: 3.1, h: 0.62,
		fontSize: 13, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: "Rótulo ordenações" });
	block(s, { x: 4.0, y: 3.35, w: RIGHT - 4.0, h: 1.4, size: 14, title: "Já se via em 2017", body: [
		t("No artigo do FedAvg, a média de dois MLPs no MNIST é ruim com "), b("inicializações diferentes"),
		t(" e boa quando os dois partem do "), b("mesmo ponto"), t(" (McMahan et al., 2017, Fig. 1)."),
	] });
	s.addNotes(nota(4));
}

// ------------------------------------------------------------------ 5. literatura
pres.addSection({ title: "Trabalhos semelhantes" });
{
	const s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Trabalhos semelhantes" });
	s.addText("4. O que a literatura já mostrou", { placeholder: "title" });
	const marcos = [
		["2017", "McMahan et al.", "média ruim com inicializações diferentes, boa com a mesma", "C1 × C2", C.accent2],
		["2018", "Garipov et al.; Draxler et al.", "mínimos ligados por curvas de perda baixa", "C4", C.accent3],
		["2020", "Frankle et al.", "mesma origem, ruído do SGD diferente: conectadas pela reta", "C2", C.accent2],
		["2022", "Entezari et al.", "conjectura: sem barreira, a menos de permutações", "C3", C.accent1],
		["2023", "Ainsworth et al.", "Git Re-Basin: barreira ≈ 0 após alinhar, melhor em redes largas", "C3 · P5", C.accent1],
		["2023", "Jordan et al.", "REPAIR: a barreira que sobra vem do colapso de variância", "C3", C.accent1],
		["2024–25", "Ferbach; Ito; Theus et al.", "teoria do alinhamento e extensão a Transformers", "recentes", C.accent6],
	];
	const yl = 2.95, x0 = 1.55, x1 = 7.6, passo = (x1 - x0) / (marcos.length - 1), bw = 1.9;
	s.addShape(pres.shapes.LINE, { x: M, y: yl, w: CW, h: 0, line: { color: HEX.sep, width: 2 }, objectName: "Linha do tempo" });
	marcos.forEach(([ano, quem, oque, cond, cor], i) => {
		const xc = x0 + i * passo, acima = i % 2 === 0;
		s.addShape(pres.shapes.OVAL, { x: xc - 0.09, y: yl - 0.09, w: 0.18, h: 0.18, fill: { color: cor }, line: { color: "FFFFFF", width: 1.5 },
			objectName: `Marco ${ano}` });
		s.addShape(pres.shapes.LINE, { x: xc, y: acima ? yl - 0.32 : yl + 0.09, w: 0, h: 0.23, line: { color: cor, width: 1.25 },
			objectName: `Haste ${ano}` });
		const y = acima ? 1.0 : yl + 0.36, h = 1.6;
		s.addText([b(`${ano} · `, { color: cor }), b(quem, { breakLine: true }), t(oque, { breakLine: true }), b(`→ ${cond}`, { color: cor })],
			{ x: xc - bw / 2, y, w: bw, h, fontSize: 12, color: C.text1, align: "center", valign: acima ? "bottom" : "top",
				margin: 0, paraSpaceAfter: 2, isTextBox: true, objectName: `${ano} ${quem}` });
	});
	s.addText("Cor = condição do nosso estudo que o trabalho embasa. Fichamento completo em docs/revisao_bibliografica.md.",
		{ x: M, y: 4.98, w: CW, h: 0.26, fontSize: 11, color: HEX.muted, margin: 0, isTextBox: true, objectName: "Legenda" });
	s.addNotes(nota(5));
}

// ------------------------------------------------------------------ 6. lacuna
{
	const s = pres.addSlide({ masterName: "DESTAQUE_AZUL", sectionTitle: "Trabalhos semelhantes" });
	s.addText("5. Lacuna e contribuição", { placeholder: "title" });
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
	s.addNotes(nota(6));
}

// ------------------------------------------------------------------ 7. pergunta
pres.addSection({ title: "Pergunta e hipóteses" });
{
	const s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Pergunta e hipóteses" });
	s.addText("6. Pergunta central", { placeholder: "title" });
	block(s, { y: 1.0, h: 0.78, size: 16, body: [
		b("Dois modelos treinados com sementes diferentes podem ser combinados pela média dos pesos sem perder desempenho?"),
	] });
	const ps = [
		["P1", "Inicializações diferentes: a reta tem barreira?"],
		["P2", "Mesma inicialização: a barreira some?"],
		["P3", "Alinhar os neurônios reduz a barreira?"],
		["P4", "A média alcança o comitê?"],
		["P5", "Como a largura muda a barreira?"],
		["P6", "Existe um caminho curvo de perda baixa?"],
	];
	s.addText(ps.flatMap(([id, txt], i) => [b(`${id}  `, { color: C.accent1 }), t(txt, { breakLine: i < ps.length - 1 })]),
		{ x: M, y: 2.0, w: 4.1, h: 2.85, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 7,
			isTextBox: true, objectName: "Perguntas específicas" });
	figura(s, "fig_barreira.png", { x: 4.75, y: 1.98, w: 3.75, aspecto: 1192 / 830,
		alt: "Definição da barreira: quanto a perda na reta sobe acima da linha que liga as perdas de A e B" });
	s.addNotes(nota(7));
}

// ------------------------------------------------------------------ 8. hipóteses
{
	const s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Pergunta e hipóteses" });
	s.addText("7. Hipóteses pré-registradas", { placeholder: "title" });
	table(s, { y: 1.0, colW: [0.6, 4.25, 1.25, 1.785], fontSize: 13, header: ["", "Hipótese", "Condição", "Previsão"], rows: [
		[[b("H1")], "Inicializações diferentes não são linearmente conectadas", "C1", "barreira > 0"],
		[[b("H2")], "Só a ordem dos dados não tira os modelos da mesma bacia", "C2", "erro < 2 p.p."],
		[[b("H3")], "Alinhar os neurônios reduz a barreira", "C3", "C3 < C1"],
		[[b("H4")], "Mesmo alinhado, o comitê continua melhor", "C3 × comitê", "comitê > média"],
		[[b("H5")], "Existe um caminho curvo de perda baixa", "C4", "C4 < C1"],
	] });
	block(s, { y: 3.9, h: 0.72, size: 14, title: "Critério de decisão, fixado antes dos experimentos", body: [
		t("IC de 95% por bootstrap sobre 10 pares; conectados = barreira de erro abaixo de 2 p.p."),
	] });
	s.addText("A seguir: Metodologia, com Matheus Felipe", { x: M, y: 4.78, w: CW, h: 0.3, fontSize: 13, bold: true,
		color: C.accent1, align: "right", margin: 0, isTextBox: true, objectName: "Próximo" });
	s.addNotes(`${nota(8)}\n\nPERGUNTAS PROVÁVEIS\n${secoes["Perguntas prováveis"].texto}`);
}

(async () => {
	await pres.writeFile({ fileName: OUT });
	await applyTheme(OUT, THEME);
	console.log("gerado:", OUT);
})();

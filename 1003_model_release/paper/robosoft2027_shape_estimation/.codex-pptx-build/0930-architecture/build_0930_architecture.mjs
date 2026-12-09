import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const SKILL_DIR = "/home/robot/.codex/plugins/cache/openai-primary-runtime/presentations/26.930.11008/skills/presentations";
const WORKSPACE_DIR = "/home/robot/PhysGaussian/cosserat_robot_model_project/paper/robosoft2027_shape_estimation";
const TMP_DIR = path.join(WORKSPACE_DIR, ".codex-pptx-build", "0930-architecture");
const FINAL_PPTX = path.join(WORKSPACE_DIR, "editable", "0930_transformer_architecture_editable.pptx");
const RUNTIME_PYTHON = "/home/robot/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";

const { resolvePresentationFont, finalizePresentation } = await import(
  pathToFileURL(path.join(SKILL_DIR, "container_tools", "artifact_tool_utils.mjs")).href,
);

await fs.mkdir(TMP_DIR, { recursive: true });
await fs.mkdir(path.dirname(FINAL_PPTX), { recursive: true });

const fontFamily = resolvePresentationFont({ fontFamily: "DejaVu Sans" });
const colors = {
  dark: "#28323C",
  gray: "#727B84",
  light: "#F5F7F8",
  blue: "#327CB8",
  blueLight: "#EAF3F9",
  cyan: "#58AFBF",
  cyanLight: "#EAF7F8",
  green: "#3B8D59",
  greenLight: "#EBF5ED",
  orange: "#DF792C",
  orangeLight: "#FFF1E5",
  purple: "#705AA7",
  purpleLight: "#F1EDF8",
  red: "#C84B47",
  redLight: "#FBEDEC",
  white: "#FFFFFF",
};

const presentation = Presentation.create({
  slideSize: { width: 1280, height: 720 },
});
const slide = presentation.slides.add();
slide.background.fill = colors.white;

function setTextStyle(shape, options = {}) {
  shape.text.style = {
    typeface: fontFamily,
    fontSize: options.fontSize ?? 18,
    bold: options.bold ?? false,
    color: options.color ?? colors.dark,
    alignment: options.alignment ?? "center",
    verticalAlignment: options.verticalAlignment ?? "middle",
    autoFit: options.autoFit ?? "shrinkText",
    wrap: "square",
    insets: options.insets ?? { top: 5, right: 7, bottom: 5, left: 7 },
  };
}

function addBox({ x, y, w, h, text = "", fill, line, fontSize = 18, bold = false, color, radius = 12, name }) {
  const shape = slide.shapes.add({
    geometry: "roundRect",
    name,
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: { style: "solid", fill: line, width: 2 },
    borderRadius: radius,
  });
  shape.text = text;
  setTextStyle(shape, { fontSize, bold, color });
  return shape;
}

function addText({ x, y, w, h, text, fontSize = 18, bold = false, color = colors.dark, alignment = "center", rotation = 0, name }) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    name,
    position: { left: x, top: y, width: w, height: h, rotation },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = text;
  setTextStyle(shape, {
    fontSize,
    bold,
    color,
    alignment,
    insets: { top: 0, right: 1, bottom: 0, left: 1 },
  });
  return shape;
}

function connect(from, to, options = {}) {
  const connector = slide.shapes.connect(from, to, {
    kind: options.kind ?? "straight",
    fromSide: options.fromSide,
    toSide: options.toSide,
    line: {
      style: options.dashed ? "dashed" : "solid",
      fill: options.color ?? colors.dark,
      width: options.width ?? 2,
    },
    head: { type: "none" },
    tail: options.head === false ? { type: "none" } : { type: "triangle", width: "sm", length: "sm" },
  });
  return connector;
}

function addPanel({ x, y, w, h, title, color, name }) {
  const body = addBox({
    x, y, w, h,
    fill: colors.white,
    line: color,
    radius: 14,
    name: `${name}-body`,
  });
  const header = addBox({
    x, y, w, h: 46,
    text: title,
    fill: color,
    line: color,
    fontSize: 20,
    bold: true,
    color: colors.white,
    radius: 14,
    name: `${name}-header`,
  });
  return { body, header };
}

addText({
  x: 45, y: 18, w: 1190, h: 38,
  text: "0930 Transformer surrogate and pre-attention state inversion",
  fontSize: 30,
  bold: true,
  name: "slide-title",
});

const leftPanel = addPanel({
  x: 22, y: 70, w: 610, h: 628,
  title: "(a) Complete 0930 surrogate and optimized state",
  color: colors.green,
  name: "complete-model",
});
const rightPanel = addPanel({
  x: 650, y: 70, w: 608, h: 628,
  title: "(b) One encoder layer, repeated 6 times",
  color: colors.blue,
  name: "encoder-detail",
});

// Left panel: complete 0930 model.
const actuation = addBox({
  x: 56, y: 132, w: 542, h: 54,
  text: "Actuation context: pull Lact shared by all tokens\n10 disk rotations α1:10; fixed base reference θ0 = 0",
  fill: colors.blueLight,
  line: colors.blue,
  fontSize: 18,
  name: "actuation-inputs",
});
const tokenIndex = addBox({
  x: 56, y: 204, w: 155, h: 78,
  text: "11 ordered tokens\nT0: fixed base\nT1:10: rotating disks",
  fill: colors.cyanLight,
  line: colors.cyan,
  fontSize: 17,
  name: "ordered-tokens",
});
const tokenDefinition = addBox({
  x: 228, y: 197, w: 370, h: 92,
  text: "Token Tj: xj ∈ ℝ⁷,  θj = αj\n[0, Lact, sin θj, cos θj,\n(θj − θj−1)/180, j/10, 𝟙j=0]",
  fill: colors.cyanLight,
  line: colors.cyan,
  fontSize: 17,
  name: "token-definition",
});
connect(actuation, tokenDefinition, { fromSide: "bottom", toSide: "top" });
connect(tokenIndex, tokenDefinition, { fromSide: "right", toSide: "left" });

const embedding = addBox({
  x: 88, y: 316, w: 478, h: 52,
  text: "feature standardization     Linear 7→320     LayerNorm + learned positional embedding",
  fill: colors.purpleLight,
  line: colors.purple,
  fontSize: 17,
  name: "input-embedding",
});
connect(tokenDefinition, embedding, { fromSide: "bottom", toSide: "top" });

const stateH0 = addBox({
  x: 202, y: 386, w: 252, h: 62,
  text: "optimized pre-attention state\nH⁽⁰⁾ + ΔH⁽⁰⁾ ∈ ℝ¹¹ˣ³²⁰",
  fill: colors.orangeLight,
  line: colors.orange,
  fontSize: 19,
  name: "optimized-h0",
});
connect(embedding, stateH0, { fromSide: "bottom", toSide: "top" });
addText({
  x: 89, y: 452, w: 477, h: 26,
  text: "Only ΔH⁽⁰⁾ is optimized. Commands and all network weights remain frozen.",
  fontSize: 14,
  color: colors.red,
  name: "frozen-note",
});

const encoderBoxes = [];
for (let index = 0; index < 6; index += 1) {
  encoderBoxes.push(addBox({
    x: 51 + index * 94, y: 491, w: 82, h: 48,
    text: `Enc. ${index + 1}`,
    fill: colors.greenLight,
    line: colors.green,
    fontSize: 17,
    name: `encoder-${index + 1}`,
  }));
}
addText({
  x: 405, y: 472, w: 192, h: 22,
  text: "6 frozen encoder layers",
  fontSize: 14,
  bold: true,
  color: colors.green,
  alignment: "right",
  name: "encoder-stack-label",
});
connect(stateH0, encoderBoxes[0], { kind: "elbow", fromSide: "bottom", toSide: "top" });
for (let index = 0; index < encoderBoxes.length - 1; index += 1) {
  connect(encoderBoxes[index], encoderBoxes[index + 1], { fromSide: "right", toSide: "left" });
}

const positionHead = addBox({
  x: 57, y: 565, w: 265, h: 68,
  text: "Position head on tokens 1–10\nLN, Linear 320, GELU, Dropout(0.1), Linear 3\nabsolute centers P̂ ∈ ℝ¹⁰ˣ³",
  fill: colors.blueLight,
  line: colors.blue,
  fontSize: 15,
  name: "position-head",
});
const directionHead = addBox({
  x: 337, y: 565, w: 265, h: 68,
  text: "Direction head on token 10\nLN, Linear 320, GELU, Dropout(0.1), Linear 3\nnormalize d̂tip ∈ S²",
  fill: colors.purpleLight,
  line: colors.purple,
  fontSize: 15,
  name: "direction-head",
});
connect(encoderBoxes[5], positionHead, { kind: "elbow", fromSide: "bottom", toSide: "top" });
connect(encoderBoxes[5], directionHead, { kind: "elbow", fromSide: "bottom", toSide: "top" });

const inverseLoss = addBox({
  x: 80, y: 649, w: 495, h: 36,
  text: "measured (p*tip, d*tip)     pose loss + priors     ∇ΔH⁽⁰⁾",
  fill: colors.redLight,
  line: colors.red,
  fontSize: 16,
  name: "inverse-loss",
});
connect(inverseLoss, stateH0, {
  kind: "curved",
  fromSide: "top",
  toSide: "bottom",
  dashed: true,
  color: colors.red,
  width: 2,
});

// Right panel: one encoder block in detail.
const layerInput = addBox({
  x: 827, y: 132, w: 254, h: 46,
  text: "input H⁽ℓ−1⁾: 11 × 320",
  fill: colors.light,
  line: colors.gray,
  fontSize: 17,
  name: "layer-input",
});
const attention = addBox({
  x: 687, y: 199, w: 534, h: 144,
  fill: colors.blueLight,
  line: colors.blue,
  name: "attention-module",
});
addText({
  x: 732, y: 207, w: 444, h: 26,
  text: "multi-head self-attention + Dropout(0.1)",
  fontSize: 21,
  bold: true,
  color: colors.blue,
  name: "attention-title",
});
const qBox = addBox({
  x: 714, y: 241, w: 105, h: 39,
  text: "Q = HWQ",
  fill: colors.white,
  line: colors.blue,
  fontSize: 17,
  name: "query-projection",
});
const kBox = addBox({
  x: 839, y: 241, w: 105, h: 39,
  text: "K = HWK",
  fill: colors.white,
  line: colors.purple,
  fontSize: 17,
  name: "key-projection",
});
const vBox = addBox({
  x: 964, y: 241, w: 105, h: 39,
  text: "V = HWV",
  fill: colors.white,
  line: colors.cyan,
  fontSize: 17,
  name: "value-projection",
});
const splitHeads = addBox({
  x: 1085, y: 234, w: 112, h: 55,
  text: "8 heads\neach 11 × 40",
  fill: colors.white,
  line: colors.blue,
  fontSize: 16,
  name: "split-heads",
});
connect(vBox, splitHeads, { fromSide: "right", toSide: "left", color: colors.blue });
addText({
  x: 712, y: 294, w: 484, h: 24,
  text: "Ah = softmax(QhKhᵀ / √40)Vh     concatenate heads + output projection",
  fontSize: 15,
  name: "attention-equation",
});
addText({
  x: 735, y: 318, w: 438, h: 18,
  text: "Each disk token reads information from all 11 tokens",
  fontSize: 14,
  color: colors.gray,
  name: "attention-note",
});
connect(layerInput, attention, { fromSide: "bottom", toSide: "top" });

const addNorm1 = addBox({
  x: 867, y: 373, w: 175, h: 45,
  text: "residual add + LayerNorm",
  fill: colors.light,
  line: colors.gray,
  fontSize: 17,
  name: "attention-add-norm",
});
connect(attention, addNorm1, { fromSide: "bottom", toSide: "top" });
connect(layerInput, addNorm1, {
  kind: "elbow",
  fromSide: "left",
  toSide: "left",
  color: colors.gray,
  head: true,
});
addText({
  x: 669, y: 357, w: 55, h: 20,
  text: "skip",
  fontSize: 14,
  color: colors.gray,
  name: "attention-skip-label",
});

const ffn = addBox({
  x: 784, y: 450, w: 340, h: 88,
  text: "token-wise feed-forward network\nLinear 320→960     GELU + Dropout(0.1)\nLinear 960→320     Dropout(0.1)",
  fill: colors.purpleLight,
  line: colors.purple,
  fontSize: 18,
  name: "feed-forward-network",
});
addText({
  x: 797, y: 540, w: 314, h: 20,
  text: "The same MLP transforms every token independently",
  fontSize: 14,
  color: colors.gray,
  name: "ffn-note",
});
connect(addNorm1, ffn, { fromSide: "bottom", toSide: "top" });

const addNorm2 = addBox({
  x: 867, y: 570, w: 175, h: 45,
  text: "residual add + LayerNorm",
  fill: colors.light,
  line: colors.gray,
  fontSize: 17,
  name: "ffn-add-norm",
});
connect(ffn, addNorm2, { fromSide: "bottom", toSide: "top" });
connect(addNorm1, addNorm2, {
  kind: "elbow",
  fromSide: "right",
  toSide: "right",
  color: colors.gray,
  head: true,
});
addText({
  x: 1188, y: 482, w: 42, h: 22,
  text: "skip",
  fontSize: 14,
  color: colors.gray,
  rotation: 90,
  name: "ffn-skip-label",
});

const layerOutput = addBox({
  x: 847, y: 642, w: 214, h: 44,
  text: "output H⁽ℓ⁾: 11 × 320",
  fill: colors.greenLight,
  line: colors.green,
  fontSize: 18,
  name: "layer-output",
});
connect(addNorm2, layerOutput, { fromSide: "bottom", toSide: "top" });

// Connectors are authored behind content. Move the white panel bodies to the
// very back so the connectors remain visible without crossing labels.
leftPanel.body.sendToBack();
rightPanel.body.sendToBack();

slide.speakerNotes.textFrame.setText(
  "Editable architecture diagram reconstructed from the deployed 0930 checkpoint: 11 tokens, input width 7, model width 320, 8 attention heads, 6 encoder layers, feed-forward width 960, dropout 0.1, position head, and terminal-direction head. During state estimation only the bounded correction to H0 is optimized; commands and trained weights remain fixed.",
);

const candidatePath = path.join(TMP_DIR, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const preview = await presentation.export({ slide, format: "png", scale: 1 });
await fs.writeFile(path.join(TMP_DIR, "slide-1.png"), new Uint8Array(await preview.arrayBuffer()));
const layout = await slide.export({ format: "layout" });
await fs.writeFile(path.join(TMP_DIR, "slide-1.layout.json"), await layout.text());

const requirements = {
  explicitTotalSlideCount: 1,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
};
const finalization = await finalizePresentation({
  ...requirements,
  workspaceDir: WORKSPACE_DIR,
  candidatePath,
  finalPath: FINAL_PPTX,
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", "12192000,6858000",
    "--validate-bullet-geometry",
    "--validate-heading-fit",
  ],
  requiredNativeTableOwnerSlides: [],
  fontPolicy: { basis: "design", families: [fontFamily] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(TMP_DIR, "0930_transformer_architecture_editable.validation.json"),
});

console.log(JSON.stringify({
  fontFamily,
  candidatePath,
  finalPath: FINAL_PPTX,
  previewPath: path.join(TMP_DIR, "slide-1.png"),
  finalization,
}, null, 2));

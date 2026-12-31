// engine.js의 세 표를 조사한 자료에서 만든다.
//   PUBLIC_GGUF           이름만으로 답할 때 세는 GGUF 파일 ← test/fixtures/gguf-public-files-<날짜>.json
//   PUBLIC_GGUF_RAM_SPLIT 전문가 층을 RAM에 나눠 둘 때의 크기 ← test/fixtures/gguf-expert-layers-<날짜>.json(파일 머리글의 층별 크기)
//   OLLAMA_FILES          'ollama run'이 받는 파일 ← 두 JSON
//   node scripts/public-gguf.mjs            → engine.js에 쓴다
//   node scripts/public-gguf.mjs --check    → 다르면 실패(test/public-files.test.mjs가 같은 함수로 확인한다)
// 다시 조사할 때는 그 JSON을 새로 만들고(방법은 JSON의 method) 이 스크립트를 돌린다.
import { readFileSync, writeFileSync } from 'node:fs';
import { LOCAL_MODELS, expertLayers } from '../engine.js';

export const FIXTURE = new URL('../test/fixtures/gguf-public-files-2026-12-31.json', import.meta.url);
export const LAYERS = new URL('../test/fixtures/gguf-expert-layers-2026-12-31.json', import.meta.url);
const ENGINE = new URL('../engine.js', import.meta.url);
const TIERS = ['Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0', 'FP16'];
const MORE = 0.03; // 더 큰 파일은 이보다 차이가 클 때만 적는다 — 그 안쪽은 '넉넉'에 남기는 여유(카드 메모리의 5%)에 든다
const LESS = 0.01; // 더 작은 파일은 권하려고 적는다 — 여유가 몇백 MB일 때는 1%도 판정을 바꾼다

const onCard = ([, bytes, inputTable, lookupTable]) => bytes - inputTable - lookupTable;
const short = ([repo, bytes, inputTable, lookupTable]) => [repo, bytes, ...(inputTable || lookupTable ? [inputTable] : []), ...(lookupTable ? [lookupTable] : [])];

// { 모델: { 단계: { counted, largest?, smallest? } } } — 각각 [저장소, 파일 바이트, 입력 단어표, 낱말 표]
export function publicGguf({ files, released }) {
  const table = {};
  for (const [model, tiers] of Object.entries(files)) {
    table[model] = {};
    for (const tier of TIERS) {
      const list = tiers[tier] || [];
      // 4비트로 출시된 모델은 출시 형식 그대로의 파일, 그 밖은 30일 동안 가장 많이 받은 파일(Ollama 목록에는 그 수가 없다)
      const counted = (tier !== 'FP16' && list.find(([repo]) => repo === released[model]))
        || list.filter((f) => f[4] !== null).reduce((a, b) => (a && a[4] >= b[4] ? a : b), null);
      if (!counted) continue;
      const ratios = (f) => [f[1] / counted[1], onCard(f) / onCard(counted)]; // 파일을 통째로 올리는 장비 · 카드 한 장
      const over = (f) => Math.max(...ratios(f));
      const under = (f) => Math.min(...ratios(f));
      const largest = list.reduce((a, b) => (over(b) > over(a) ? b : a));
      const smallest = list.reduce((a, b) => (under(b) < under(a) ? b : a));
      table[model][tier] = {
        counted: short(counted),
        ...(over(largest) > 1 + MORE ? { largest: short(largest) } : {}),
        ...(under(smallest) < 1 - LESS ? { smallest: short(smallest) } : {}),
      };
    }
  }
  return table;
}

// [카드에 남는 몫, 가장 큰 전문가 텐서, 토큰 임베딩, [한 층의 전문가 바이트, 이어지는 층 수, …]]
function splitOf(m, f) {
  const sum = (list) => list.reduce((a, b) => a + b, 0);
  const sizes = f.layerBytes.flatMap(([bytes, n]) => Array(n).fill(bytes));
  const count = expertLayers(m).layers.length;
  const draft = m.experts.draftOnCard ? sum(sizes.slice(count)) : 0; // 파일 끝의 초안용(MTP) 층
  const onlyInRam = f.model.startsWith('google/gemma') ? 0 : f.tokenEmbeddingBytes; // Gemma는 출력층이 토큰 임베딩과 같은 텐서라 카드에도 있다
  const runs = [];
  for (const bytes of sizes.slice(0, count)) if (runs.at(-2) === bytes) runs[runs.length - 1] += 1; else runs.push(bytes, 1);
  return [f.fileBytes - f.tableBytes - sum(sizes) + draft - onlyInRam, f.largestTensor, f.tokenEmbeddingBytes, runs];
}
// { 모델: { 단계: { counted, largest? } } }
export function ramSplits({ files }, table) {
  const result = {};
  for (const m of LOCAL_MODELS.filter((x) => x.experts)) {
    const read = files.filter((f) => m.aliases?.includes(f.model));
    const tiers = {};
    for (const tier of TIERS) {
      const { counted, largest } = table[m.name]?.[tier] || {};
      const of = ([repo, bytes]) => {
        const f = read.find((x) => x.repo === repo && x.fileBytes === bytes);
        if (!f) throw new Error(`${m.name} ${tier}: the layer sizes of ${repo} (${bytes} bytes) are not in ${LAYERS.pathname}`);
        return splitOf(m, f);
      };
      if (counted) tiers[tier] = { counted: of(counted), ...(largest ? { largest: of(largest) } : {}) };
      // 공개 파일이 출시 4비트를 더 큰 정밀도로 다시 만든 것뿐인 모델(DeepSeek-V4-Pro): 전문가가 아닌 몫만 쓰고, 전문가는 출시 크기로 센다
      const rebuilt = !table[m.name] && read.find((f) => f.tier === tier);
      if (rebuilt) { const [rest, , embedding] = splitOf(m, rebuilt); tiers[tier] = { counted: [rest, 0, embedding, []] }; }
    }
    if (Object.keys(tiers).length) result[m.name] = tiers;
  }
  return result;
}

// { 모델: { tier, format?, file: [저장소, 바이트, 입력 단어표, 낱말 표], encoder?, draft?, split? } } — 'ollama run <이름>'이 받는 파일.
//   tier 이 파일로 답할 단계: 크기가 같은 파일이 목록에 있으면 그 단계, 아니면 Ollama가 적은 형식, 그것도 우리 단계가 아니면(NVFP4 · IQ4_NL) Q4_K_M 자리.
//   format 우리 단계가 아닌 형식의 이름. encoder · draft 따로 받아 함께 올리는 이미지 인코더 · 초안 모델의 바이트. split 전문가가 있는 모델의 층별 크기
export function ollamaFiles({ files, ollama }, { files: headers }) {
  return Object.fromEntries(Object.entries(ollama).map(([model, [tag, type, bytes, inputTable, lookupTable, encoder, draft]]) => {
    const m = LOCAL_MODELS.find((x) => x.name === model);
    const listed = TIERS.find((tier) => files[model][tier]?.some((f) => f[1] === bytes));
    const repo = `ollama.com/library/${tag}`;
    const f = m.experts && headers.find((x) => x.repo === repo && x.fileBytes === bytes);
    if (m.experts && !f) throw new Error(`${model}: the layer sizes of ${repo} are not in ${LAYERS.pathname}`);
    return [model, {
      tier: listed ?? (TIERS.includes(type) ? type : 'Q4_K_M'), ...(TIERS.includes(type) ? {} : { format: type }), file: short([repo, bytes, inputTable, lookupTable]),
      ...(encoder ? { encoder } : {}), ...(draft ? { draft } : {}), ...(f ? { split: splitOf(m, f) } : {}),
    }];
  }));
}

const quoted = (value) => JSON.stringify(value).replaceAll('"', "'").replaceAll(',', ', ');
const entry = (listed) => `{ ${Object.entries(listed).map(([key, value]) => `${key}: ${quoted(value)}`).join(', ')} }`;
const flat = (name, table) => `const ${name} = {\n${Object.entries(table).map(([model, listed]) => `  '${model}': ${entry(listed)},`).join('\n')}\n};\n`;
const source = (name, table) => {
  const lines = Object.entries(table).flatMap(([model, tiers]) => [`  '${model}': {`, ...Object.entries(tiers).map(([tier, listed]) => `    ${tier}: ${entry(listed)},`), '  },']);
  return `const ${name} = {\n${lines.join('\n')}\n};\n`;
};

if (process.argv[1] && import.meta.url === new URL(process.argv[1], 'file:').href) {
  const read = (url) => JSON.parse(readFileSync(url, 'utf8'));
  const files = publicGguf(read(FIXTURE));
  const tables = {
    PUBLIC_GGUF: source('PUBLIC_GGUF', files),
    PUBLIC_GGUF_RAM_SPLIT: source('PUBLIC_GGUF_RAM_SPLIT', ramSplits(read(LAYERS), files)),
    OLLAMA_FILES: flat('OLLAMA_FILES', ollamaFiles(read(FIXTURE), read(LAYERS))),
  };
  const engine = readFileSync(ENGINE, 'utf8');
  let next = engine;
  for (const [name, text] of Object.entries(tables)) {
    const block = new RegExp(`const ${name} = \\{\\n(?:[\\s\\S]*?\\n)??\\};\\n`); // 빈 표도 표에서 끝난다
    if (!block.test(next)) throw new Error(`engine.js has no ${name} table`);
    next = next.replace(block, () => text);
  }
  if (process.argv.includes('--check')) {
    if (next !== engine) { console.error('the tables in engine.js differ from the fixtures — run: node scripts/public-gguf.mjs'); process.exitCode = 1; }
  } else writeFileSync(ENGINE, next);
}

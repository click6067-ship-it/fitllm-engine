// Reads the stored raw answers and prints the tables of README.md.  node benchmarks/2026-12-31-rtx-4090/table.mjs
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const json = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
export const questions = json('./questions.json');
export const tools = json('./tools.json');

const GIB = 1024 ** 3;
const VALUE = { // in GiB: every tool compares its "GB" with a 24 GB card, which has 24 GiB
  'gguf-parser': (a) => a.estimate.items[0].vrams[0].nonuma / GIB,
  oobabooga: (a) => Number(/(\d+) MiB/.exec(a.output.data[0])[1]) / 1024,
  canirun: (a) => a.estimated.vramRequiredGb,
  llmfit: (a) => a.minimum.vram_gb,
  whichllm: (a) => a.vram_by_quant.Q4_K_M.vram_bytes / GIB,
  'fitllm-file': (a) => a.usedGB,
  'fitllm-name': (a) => a.usedGB,
};

// → [{ id, gib, error, scored }]. scored = the tool was asked for the cache that was measured
export const answers = (tool) => questions.map((q) => {
  const gib = VALUE[tool.id](json(`./raw/${tool.id}/${q.id}.json`));
  return { id: q.id, gib, error: gib - q.measuredMiB / 1024, scored: !tool.cache || tool.cache === q.kvBits };
});

export function summary(tool) {
  const errors = answers(tool).filter((a) => a.scored).map((a) => a.error);
  return {
    scored: errors.length, mean: errors.reduce((sum, e) => sum + Math.abs(e), 0) / errors.length,
    lowest: Math.min(...errors), highest: Math.max(...errors), below: errors.filter((e) => e < 0).length,
  };
}

const signed = (n) => `${n < 0 ? '−' : '+'}${Math.abs(n).toFixed(2)}`;
const table = (rows) => [rows[0], rows[0].map((_, i) => (i ? '---:' : '---')), ...rows.slice(1)].map((cells) => `| ${cells.join(' | ')} |`).join('\n');
const label = { file: 'the file', name: "the model's name" };

export function readmeTables() {
  const overview = table([
    ['Calculator', 'Given', 'Average distance', 'Lowest', 'Highest', 'Answers below the reading'],
    ...tools.map((t) => { const s = summary(t); return [`${t.name} ${t.version}`, label[t.given], `${s.mean.toFixed(2)} GiB`, signed(s.lowest), signed(s.highest), `${s.below} of ${s.scored}`]; }),
  ]);
  const every = table([
    ['Setup', 'Measured', ...tools.map((t) => (t.id.startsWith('fitllm') ? `FitLLM, ${t.given}` : t.name))],
    ...questions.map((q) => [
      `${q.model}, ${q.ctx / 1024}K, ${q.kvBits}-bit cache`, (q.measuredMiB / 1024).toFixed(2),
      ...tools.map((t) => { const a = answers(t).find((x) => x.id === q.id); return a.scored ? a.gib.toFixed(2) : `(${a.gib.toFixed(2)})`; }),
    ]),
  ]);
  return [overview, every];
}

if (import.meta.url === pathToFileURL(process.argv[1] || '').href) console.log(readmeTables().join('\n\n'));

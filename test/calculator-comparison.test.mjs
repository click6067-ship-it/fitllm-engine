// benchmarks/2026-12-31-rtx-4090 — the same twelve questions to several calculators. The published tables must come from the stored raw answers.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { answers, questions, readmeTables, summary, tools } from '../benchmarks/2026-12-31-rtx-4090/table.mjs';

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
const FOLDER = 'benchmarks/2026-12-31-rtx-4090';

test('the questions are the twelve stored readings, with the file that was measured', () => {
  const measured = new Map(JSON.parse(read('fixtures/measured.json')).map((m) => [m.caseId, m]));
  assert.equal(questions.length, 12);
  for (const q of questions) {
    const m = measured.get(q.caseId);
    assert.deepEqual([q.measuredMiB, q.ctx, q.kvBits], [m.measuredMiB, m.ctx, m.kvBits], q.id);
    const [repo, revision] = m.modelRevision.split(' ')[0].split('@');
    assert.ok(q.file.startsWith(`https://huggingface.co/${repo}/resolve/${revision}/`), q.id);
    assert.ok(m.modelRevision.includes(`${q.fileBytes.toLocaleString('en-US')} B`), q.id);
  }
});

test('the README shows what the raw answers say, every answer of every tool', () => {
  const readme = read(`${FOLDER}/README.md`);
  for (const table of readmeTables()) assert.ok(readme.includes(table), table.slice(0, 200));
  for (const tool of tools) {
    assert.equal(answers(tool).length, 12, tool.id);
    for (const a of answers(tool)) assert.ok(a.gib > 5 && a.gib < 60, `${tool.id} ${a.id}: ${a.gib}`);
    for (const part of [tool.version, tool.url, tool.command]) assert.ok(readme.includes(part), `${tool.id}: ${part}`);
  }
});

test('an answer for another cache than the one that was measured is shown but not scored', () => {
  const scored = Object.fromEntries(tools.map((t) => [t.id, summary(t).scored]));
  assert.deepEqual(scored, { 'gguf-parser': 12, oobabooga: 12, 'fitllm-file': 12, canirun: 11, llmfit: 12, whichllm: 11, 'fitllm-name': 12 });
});

test('the page says what it cannot show, and claims nothing it cannot', () => {
  const readme = read(`${FOLDER}/README.md`);
  assert.match(readme, /corrected with them in front of us/);
  assert.match(readme, /too few to rank/);
  assert.match(readme, /TypeError/); // the calculator that was left out, and why
  assert.doesNotMatch(readme, /most accurate|#1|\bbest\b|beats?\b|\bwins?\b|winner|outperform|more accurate/i);
  assert.match(read('benchmarks/README.md'), /2026-12-31-rtx-4090[\s\S]{0,400}does not (?:clear|unlock)/);
  assert.match(read('README.md'), /benchmarks\/2026-12-31-rtx-4090/);
});

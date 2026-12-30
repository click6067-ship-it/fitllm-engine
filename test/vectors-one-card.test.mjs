// 표준 벡터가 그래픽카드 한 장 계산의 각 항을 실제로 지키는지 — 한 항만 틀리게 만든 엔진은 벡터를 통과하면 안 된다.
// 2.25.0 검토에서 마스크 0 · 배치 칸 없음 · Q8 스케일 1인 구현이 각각 53/53으로 통과했다(판정만 비교해서 수백 MiB 누락을 놓쳤다).
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const root = new URL('..', import.meta.url).pathname;
const source = readFileSync(join(root, 'engine.js'), 'utf8');
const MUTATIONS = [
  ['no attention mask', 'const LLAMACPP_MASK_BYTES = 2;', 'const LLAMACPP_MASK_BYTES = 0;'],
  ['no batch cells in the sliding cache', 'padCells((model.slidingWindow || 0) + LLAMACPP_UBATCH)', 'padCells(model.slidingWindow || 0)'],
  ['8-bit cache without the block scale', '{ 8: 34 / 32, 4: 18 / 16 }', '{ 8: 1, 4: 18 / 16 }'],
  ['4-bit cache without the block scale', '{ 8: 34 / 32, 4: 18 / 16 }', '{ 8: 34 / 32, 4: 1 }'],
  ['no rounding up to 256 cells', 'const padCells = (n) => Math.ceil(n / LLAMACPP_PAD) * LLAMACPP_PAD;', 'const padCells = (n) => n;'],
  ['no width in the compute buffer', '((vocab + 2 * hidden) * ubatchOf(ctx) * 4)', '(vocab * ubatchOf(ctx) * 4)'],
  ['a 512-token batch in a 300-token context', 'const ubatchOf = (ctx) => Math.min(LLAMACPP_UBATCH, Math.max(1, ctx));', 'const ubatchOf = () => LLAMACPP_UBATCH;'],
  ['a batch rounded up with the cells', 'const ubatchOf = (ctx) => Math.min(LLAMACPP_UBATCH, Math.max(1, ctx));', 'const ubatchOf = (ctx) => Math.min(LLAMACPP_UBATCH, padCells(Math.max(1, ctx)));'],
  ['no compute-buffer margin', 'const LLAMACPP_COMPUTE_MARGIN_GB = 64 / 1024;', 'const LLAMACPP_COMPUTE_MARGIN_GB = 0;'],
  ['12% of the weights again', '    paramOverhead = 0;\n', '    paramOverhead = calcParamMemory(model, quant.weightBpw, device).totalGB * WEIGHT_OVERHEAD_RATIO;\n'],
  ['block scale on DeepSeek fixed buffers', '(ck.stateBytes || 0) + (ck.workspaceBytes || 0)', '((ck.stateBytes || 0) + (ck.workspaceBytes || 0)) * (bpe === 0.5625 ? 1.125 : 1)'],
  ['every Gemma 4 E4B layer owns a cache', 'globalAttnLayers: 4,\n    slidingAttnLayers: 20,', 'globalAttnLayers: 7,\n    slidingAttnLayers: 35,'],
];

function runVectors(engine) {
  const dir = mkdtempSync(join(tmpdir(), 'fitllm-vectors-'));
  try {
    mkdirSync(join(dir, 'vectors'));
    cpSync(join(root, 'vectors'), join(dir, 'vectors'), { recursive: true });
    writeFileSync(join(dir, 'package.json'), '{"type":"module"}');
    writeFileSync(join(dir, 'engine.js'), engine);
    return spawnSync(process.execPath, [join(dir, 'vectors', 'run.mjs')], { encoding: 'utf8' });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('the shipped engine passes every vector', () => {
  const run = runVectors(source);
  assert.equal(run.status, 0, run.stderr);
});

for (const [name, from, to] of MUTATIONS) {
  test(`vectors reject an engine with: ${name}`, () => {
    assert.equal(source.split(from).length, 2, `the line this mutation edits moved: ${from}`);
    const run = runVectors(source.replace(from, to));
    assert.equal(run.status, 1, `passed all vectors (${run.stdout.trim().split('\n').at(-1)})`);
    assert.match(run.stderr, /^FAIL /m);
  });
}

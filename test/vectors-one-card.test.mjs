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
  ['12% of the weights again', '  if (countsLlamaCpp(model, bits, device)) return 0;', '  if (countsLlamaCpp(model, bits, device)) return WEIGHT_OVERHEAD_RATIO;'],
  ['Mac: 12% of the weights again', '? 0 : MLX_GROUP_BITS / bits;', '? 0 : WEIGHT_OVERHEAD_RATIO;'],
  ['Mac: no score table', 'return { tableGB: table / 1024 ** 3,', 'return { tableGB: 0,'],
  ['Mac: a score table without its mask', '* keys * (heads * 2 + 1)', '* keys * heads * 2'],
  ['Mac: M5 counted like M4', 'chipGeneration(device.chip) < 5', 'chipGeneration(device.chip) < 99'],
  ['Mac: no table at all on an M5', 'return Math.min(step, from - 1);', 'return 0;'],
  ['Mac: head width 512 as fast as 256 on an M5', 'width === 512 ? Math.max(1024, 32 * (Math.ceil(1024 / heads) - 1) + 1)', 'width === 512 ? 512'],
  ['Mac: no table for a quantized cache', 'if (kvBits >= 16 && MLX_TABLE_FREE_WIDTHS.includes(width)) return 0;', 'if (MLX_TABLE_FREE_WIDTHS.includes(width)) return 0;'],
  ['Mac: a sliding-window cache quantized', 'return kvBits < 16 && mlxCacheStaysF16(model);', 'return false;'],
  ['Mac: head width 64 needs a table', 'const MLX_TABLE_FREE_WIDTHS = [64, ', 'const MLX_TABLE_FREE_WIDTHS = ['],
  ['Mac: the prompt step ignored', 'Math.min(device.prefillStep || MLX_PREFILL_STEP, Math.max(1, ctx))', 'Math.min(MLX_PREFILL_STEP, Math.max(1, ctx))'],
  ['Mac: a step longer than the context', 'Math.min(device.prefillStep || MLX_PREFILL_STEP, Math.max(1, ctx))', '(device.prefillStep || MLX_PREFILL_STEP)'],
  ['Mac: a sliding cache without the step', '(model.slidingWindow || 0) + mlxStep(ctx, device) - 1, bpe', '(model.slidingWindow || 0), bpe'],
  ['Mac: one table for compressed attention', '(heads * 2 * 2 + 1)', '(heads * 2 + 1)'],
  ['Mac: keys and values not unpacked for compressed attention', ' + heads * cells * 2 * model.kvHeadDim * 2;', ';'],
  ['Mac: no copy of a growing cache', 'workGB: (copy + chunk)', 'workGB: (chunk)'],
  ['Mac: nothing for linear layers', 'workGB: (copy + chunk)', 'workGB: (copy)'],
  ['Mac: a GGUF file counted as an MLX build', 'const countsLlamaCpp = (model, bits, device) => isSingleDiscreteCard(device) || isMacGguf(model, bits, device);', 'const countsLlamaCpp = (model, bits, device) => isSingleDiscreteCard(device);'],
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

// 맥(MLX): 긴 프롬프트를 읽을 때 잡는 메모리. 정답지 = 사람들이 공개한 mlx-lm의 최대 메모리 기록 49건(fixtures/mlx-peak-memory-2026-12-31.json).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { LOCAL_MODELS, GPU_QUANTS, appleDevice, appleChipName, simulate, calcMaxContext, calcRuntimeOverhead, suggestFix, gpuDevice, GPUS } from '../engine.js';

const { builds, readings } = JSON.parse(readFileSync(new URL('./fixtures/mlx-peak-memory-2026-12-31.json', import.meta.url), 'utf8'));
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const GiB = 1024 ** 3;
const CLI = fileURLToPath(new URL('../bin/fitllm.mjs', import.meta.url));
const cli = (...args) => { const r = spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' }); return { code: r.status, out: r.stdout + r.stderr }; };
const Q4 = GPU_QUANTS.find((q) => q.tier === 'Q4_K_M').bpw;
// 모델 몫 = 전체에서 macOS 몫을 뺀 값 · 가중치 = 파라미터 + 스케일·바이어스
const own = (s) => s.used - s.device._os;
const weightsOf = (s) => s.param + calcRuntimeOverhead(s.model, s.ctx, s.quant, s.device).paramOverheadGB;

test('the count is never below a published mlx-lm peak and at most 2.0 GiB above it, weights taken from the measured build', () => {
  assert.equal(readings.length, 49);
  let worst = 0;
  for (const r of readings) {
    const b = builds[r.build];
    const model = b.model ? row(b.model) : b.shape;
    const s = simulate(model, appleDevice(128, { prefillStep: r.prefillStep }), r.prompt + r.generated, { weightBpw: b.bits, kvBits: 16 });
    // 가중치는 잰 묶음의 실제 바이트로 바꿔 넣는다 — 여기서 보는 것은 가중치 밖의 몫이다
    const counted = own(s) - weightsOf(s) + b.textBytes / GiB;
    const read = r.peakGB * 1e9 / GiB;
    const over = counted - read;
    worst = Math.max(worst, over);
    assert.ok(over >= 0, `${r.build} ${r.prompt} step ${r.prefillStep}: counted ${counted.toFixed(2)} < read ${read.toFixed(2)} GiB`);
    assert.ok(over <= 2.0, `${r.build} ${r.prompt} step ${r.prefillStep}: counted ${counted.toFixed(2)} is ${over.toFixed(2)} GiB above ${read.toFixed(2)}`);
  }
  assert.ok(worst > 1, 'the margin is the 1 GiB kept for the program around MLX');
});

test('our own weights for a Mac build are within -1% and +6% of the file, except where the row includes the vision tower', () => {
  for (const [id, b] of Object.entries(builds)) {
    if (!b.model || b.bits === 3 || /gemma/.test(id)) continue;
    const s = simulate(row(b.model), 128, 8192, { weightBpw: b.bits, kvBits: 16 });
    const ratio = weightsOf(s) / (b.textBytes / GiB);
    assert.ok(ratio > 0.99 && ratio < 1.06, `${id} ${ratio.toFixed(3)}`);
  }
  // Gemma 행의 보정값은 비전 타워까지 든 저장소 전체 크기다: 26B 4비트 = 14,200,055,868 + 1,140,925,536 B
  const g = simulate(row('Gemma 4 26b A4B'), 128, 8192, { weightBpw: 4, kvBits: 16 });
  const whole = (14200055868 + 1140925536) / GiB;
  assert.ok(Math.abs(weightsOf(g) / whole - 1) < 0.01);
});

test('the score table: heads x 2,048 x context x 2 bytes, smaller with a smaller prompt step', () => {
  const m = row('Qwen 3.8 27B');
  const at = (o, kvBits = 16, ctx = 131072) => simulate(m, appleDevice(128, o), ctx, { weightBpw: 4, kvBits });
  const table = (step) => (24 * step * 131072 * 2 + step * 131072) / GiB; // 점수 + 마스크
  const hybrid = (step) => (48 * 5120 * 4 * step) / GiB;
  for (const step of [2048, 1024, 512, 256]) {
    assert.ok(Math.abs(at({ prefillStep: 2048 }).used - at({ prefillStep: step }).used - (table(2048) - table(step)) - (hybrid(2048) - hybrid(step))) < 1e-9, String(step));
  }
  assert.equal(at({}).used, at({ prefillStep: 2048 }).used);
  assert.throws(() => appleDevice(64, { prefillStep: 0 }), /prompt step/);
});

test('head widths 64 to 128 need no table; M5 and newer chips need none for 256 and 512, unless the cache is quantized', () => {
  const used = (name, chip, kvBits = 16) => simulate(row(name), appleDevice(128, { chip }), 65536, { weightBpw: 4, kvBits }).used;
  for (const name of ['gpt-oss-20b', 'Llama-3.1-8B-Instruct', 'Muse-Glimmer-1.5-30B']) assert.equal(used(name, 'M4 Max'), used(name, 'M5 Max'), name);
  for (const [name, heads] of [['Qwen 3.8 27B', 24], ['Gemma 4 31b', 32], ['Qwen 3.6 35B-A3B', 16]]) {
    const saved = used(name, 'M4 Max') - used(name, 'M5 Max');
    assert.ok(Math.abs(saved - (heads * 2048 * 65536 * 2 + 2048 * 65536) / GiB) < 1e-9, `${name} ${saved}`);
    assert.equal(used(name, 'M4 Max', 8), used(name, 'M5 Max', 8), name); // mlx-lm의 양자화 캐시 경로는 칩과 상관없이 표를 만든다
    assert.equal(used(name, undefined), used(name, 'M1'), name); // 칩을 모르면 표가 필요한 쪽으로 센다
  }
  assert.throws(() => appleDevice(64, { chip: 'M99' }), /unknown Apple chip/);
});

test('GLM-4.7-Flash style attention builds two tables and unpacks its keys and values', () => {
  const m = row('GLM-4.7-Flash');
  const s = (ctx) => simulate(m, 128, ctx, { weightBpw: 4, kvBits: 16 }).used;
  const perToken = (s(131072) - s(65536)) * GiB / 65536;
  const cache = 47 * (512 + 64) * 2;
  assert.equal(Math.round(perToken), cache + 20 * 2048 * 2 * 2 + 2048 + 20 * 2 * 256 * 2 + (512 + 64) * 2);
});

test('published outcomes: a 24 GB Mac runs out at 16K, a 36 GB Mac holds 64K', () => {
  const m = row('Qwen 3.8 27B');
  // https://github.com/ollama/ollama/issues/19857 — M4 Pro 24GB, 4비트, num_ctx 16384: Metal 메모리 부족
  assert.equal(simulate(m, 24, 16384, { weightBpw: 4, kvBits: 16 }).verdict, 'no');
  // NVSpool 표 — M4 Max 36GB에서 64K까지 돌았다
  assert.notEqual(simulate(m, 36, 65536, { weightBpw: 4, kvBits: 16 }).verdict, 'no');
});

test('the longest context of a Mac is the longest one the verdict accepts', () => {
  for (const name of ['Qwen 3.8 27B', 'Qwen 3.6 35B-A3B', 'Gemma 4 31b', 'gpt-oss-20b', 'GLM-4.7-Flash', 'Qwen4-35B-A3B']) {
    for (const ram of [24, 36, 64]) for (const kvBits of [16, 8]) {
      const m = row(name); const q = { weightBpw: 4, kvBits };
      const max = calcMaxContext(m, ram, q);
      if (max > 0) assert.equal(simulate(m, ram, max, q).verdict, 'yes', `${name} ${ram} ${max}`);
      if (max < m.maxContext) assert.notEqual(simulate(m, ram, max + 1, q).verdict, 'yes', `${name} ${ram} ${max}+1`);
    }
  }
});

test('GGUF on a Mac is llama.cpp: file size, its buffers, no MLX table', () => {
  const m = row('Qwen 3.8 27B');
  const mac = simulate(m, 64, 65536, { weightBpw: Q4, kvBits: 16 });
  const card = simulate(m, gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')), 65536, { weightBpw: Q4, kvBits: 16 });
  assert.ok(Math.abs((mac.used - mac.reserve) - (card.used - card.reserve)) < 1e-9, `${mac.used - mac.reserve} ${card.used - card.reserve}`);
});

test('CLI: a GGUF tier on a Mac is answered as that file, not silently as 8-bit', () => {
  const r = JSON.parse(cli('Qwen3.8-27B', '--mac', '36', '--quant', 'Q4_K_M', '--ctx', '65536', '--json').out);
  assert.equal(r.quant, 'Q4_K_M');
  assert.notEqual(r.verdict, 'no');
  assert.match(cli('Qwen3.8-27B', '--mac', '36', '--quant', 'Q4_K_M').out, /@ Q4_K_M/);
  const bad = cli('Qwen3.8-27B', '--mac', '36', '--quant', 'Q4_K_X');
  assert.equal(bad.code, 2, bad.out);
  assert.match(bad.out, /Q4_K_X/);
});

test('CLI: the chip can be named, and the smaller prompt step is offered when it makes the model fit', () => {
  const m4 = JSON.parse(cli('Qwen3.8-27B', '--mac', '48', '--quant', '4', '--ctx', '131072', '--json').out);
  const m5 = JSON.parse(cli('Qwen3.8-27B', '--mac', 'M5 Pro 48', '--quant', '4', '--ctx', '131072', '--json').out);
  assert.ok(m4.promptTableGB > 12 && m5.promptTableGB === 0, JSON.stringify([m4, m5]));
  assert.ok(m4.breakdown.overheadGB > m4.promptTableGB); // 표는 overhead 안에 든다 — 분해의 합은 그대로 usedGB
  assert.equal(m5.memoryGB, 48);
  assert.match(m5.hardware, /M5 Pro/);
  assert.equal(cli('Qwen3.8-27B', '--mac', 'M9 48').code, 2);
  const tight = cli('Qwen3.8-27B', '--mac', '36', '--quant', '4', '--ctx', '131072');
  assert.equal(tight.code, 1, tight.out);
  assert.match(tight.out, /--prefill-step-size 512/);
  assert.match(tight.out, /M5/);
});

test('the premise says which chip was counted', () => {
  const ids = (chip, ctx, kvBits = 16, name = 'Qwen 3.8 27B') => (simulate(row(name), appleDevice(64, { chip }), ctx, { weightBpw: 4, kvBits }).structuralAssumptions || []).map((a) => a.id).filter((id) => id.startsWith('mlx'));
  assert.deepEqual(ids(undefined, 131072), ['mlx-prompt-score-table']);
  assert.deepEqual(ids('M4 Max', 131072), ['mlx-prompt-score-table']);
  assert.deepEqual(ids('M5 Max', 131072), ['mlx-no-prompt-score-table']);
  assert.deepEqual(ids('M5 Max', 131072, 8), ['mlx-prompt-score-table']);
  assert.deepEqual(ids(undefined, 512), []); // 표가 작으면 말하지 않는다
  assert.deepEqual(ids(undefined, 131072, 16, 'gpt-oss-20b'), []);
  assert.deepEqual(ids('M5 Max', 131072, 16, 'GLM-4.7-Flash'), ['mlx-prompt-score-table']);
  assert.deepEqual(ids(undefined, 131072, 16, 'DeepSeek-V4-Flash'), ['mlx-long-prompt-not-measured']);
  const text = simulate(row('Qwen 3.8 27B'), 64, 131072, { weightBpw: Q4, kvBits: 16 }).structuralAssumptions || [];
  assert.ok(!text.some((a) => a.id.startsWith('mlx')), 'a GGUF file does not run on MLX');
});

test('suggestions keep the chip and offer the smaller prompt step first', () => {
  const m = row('Qwen 3.8 27B'); const q = { weightBpw: 4, kvBits: 16 };
  assert.deepEqual([suggestFix(m, 36, 131072, q).kind, suggestFix(m, 36, 131072, q).step], ['step', 512]);
  // M5는 표가 없으니 더 작은 묶음을 권할 이유가 없다
  assert.notEqual(suggestFix(m, appleDevice(24, { chip: 'M5' }), 131072, q).kind, 'step');
  assert.equal(suggestFix(m, 16, 131072, { weightBpw: 4, kvBits: 16 }).kind, 'ram');
});

test('chip names from the system or from the user', () => {
  assert.equal(appleChipName('Apple M5 Max'), 'M5 Max');
  assert.equal(appleChipName('m3 ultra'), 'M3 Ultra');
  assert.equal(appleChipName('Apple M6 Pro'), 'M6'); // 아직 목록에 없는 등급은 같은 세대로
  for (const x of ['M9', 'Intel(R) Core(TM) i7', '', null, 'M5 Maxi']) assert.equal(appleChipName(x), null, String(x));
});

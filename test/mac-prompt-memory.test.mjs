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

// MLX 0.32.5 · 0.33.0 scaled_dot_product_attention.cpp use_fallback(): M5부터는 묶음이 길어야 표 없이 계산한다 — 폭 256은 512토큰(헤드 8개 미만이면 1,024),
// 폭 512는 1,024토큰이면서 헤드 × 32토큰 블록이 1,024개 이상. 프롬프트의 마지막 묶음은 1~2,048토큰 어느 길이든 될 수 있으므로 그보다 짧은 가장 긴 묶음을 센다.
test('head widths 64 to 128 need no table; an M5 or newer needs one only for steps too short for its fast path', () => {
  const at = (name, chip, kvBits = 16, step) => simulate(row(name), appleDevice(128, { chip, ...(step && { prefillStep: step }) }), 65536, { weightBpw: 4, kvBits });
  const table = (heads, rows) => (heads * rows * 65536 * 2 + rows * 65536) / GiB;
  for (const name of ['gpt-oss-20b', 'Llama-3.1-8B-Instruct', 'Muse-Glimmer-1.5-30B']) for (const chip of ['M4 Max', 'M5 Max']) assert.equal(at(name, chip).promptTableGB, 0, name);
  for (const [name, heads, rows] of [['Qwen 3.8 27B', 24, 511], ['Qwen 3.6 35B-A3B', 16, 511], ['Gemma 4 31b', 32, 1023], ['Gemma 4 26b A4B', 16, 2016], ['Gemma 4 e2b', 8, 2048]]) {
    assert.ok(Math.abs(at(name, 'M4 Max').promptTableGB - table(heads, 2048)) < 1e-9, `${name} M4 ${at(name, 'M4 Max').promptTableGB}`);
    assert.ok(Math.abs(at(name, 'M5 Max').promptTableGB - table(heads, rows)) < 1e-9, `${name} M5 ${at(name, 'M5 Max').promptTableGB}`);
    assert.equal(at(name, undefined).used, at(name, 'M1').used, name); // 칩을 모르면 M1–M4로 센다
  }
  assert.equal(at('Qwen 3.8 27B', 'M4 Max', 8).used, at('Qwen 3.8 27B', 'M5 Max', 8).used); // mlx-lm의 양자화 캐시 경로는 칩과 상관없이 표를 만든다
  // 256토큰씩 읽게 하면 M5에서도 모든 묶음이 표를 만든다
  assert.ok(Math.abs(at('Qwen 3.8 27B', 'M5 Max', 16, 256).promptTableGB - table(24, 256)) < 1e-9);
  assert.throws(() => appleDevice(64, { chip: 'M99' }), /unknown Apple chip/);
});

// mlx-lm --kv-bits: 회전 캐시(슬라이딩 창)는 "RotatingKVCache Quantization NYI"로 멈추고, 압축 캐시는 GLM-4.7-Flash에서 멈추고 GLM-5.x·DeepSeek에서는 16비트로 남는다
//   https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/cache.py (RotatingKVCache.to_quantized · CacheList)
//   gpt-oss: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/base.py ("Quantized SDPA does not support attention sinks")
test('an 8-bit or 4-bit cache is counted only for models whose cache mlx-lm can quantize', () => {
  const at = (name, kvBits, bits = 4) => simulate(row(name), 128, 65536, { weightBpw: bits, kvBits });
  for (const name of ['gpt-oss-20b', 'Gemma 4 31b', 'Gemma-3-1B-it', 'Laguna XS 2.1', 'GLM-4.7-Flash', 'GLM-5.4', 'DeepSeek-V4-Flash', 'Muse-Glimmer-1.5-30B']) for (const kvBits of [8, 4]) {
    const s = at(name, kvBits);
    assert.equal(s.kvBits, 16, name);
    assert.equal(s.used, at(name, 16).used, name);
    assert.ok(s.structuralAssumptions.some((a) => a.id === 'mlx-unquantizable-kv-cache'), name);
    assert.equal(calcMaxContext(row(name), 128, { weightBpw: 4, kvBits }), calcMaxContext(row(name), 128, { weightBpw: 4, kvBits: 16 }), name);
  }
  for (const name of ['Qwen 3.8 27B', 'Llama-3.1-8B-Instruct', 'Granite-4.2-30B']) {
    assert.equal(at(name, 8).kvBits, 8, name);
    assert.ok(at(name, 8).kv < at(name, 16).kv, name);
  }
  // GGUF 파일은 llama.cpp가 읽는다 — 거기서는 되는 캐시다
  assert.equal(simulate(row('Gemma 4 31b'), 128, 65536, { weightBpw: Q4, kvBits: 8 }).kvBits, 8);
  const refused = cli('gpt-oss-20b', '--mac', '48', '--quant', '4', '--kv', '4', '--ctx', '32768');
  assert.equal(refused.code, 2, refused.out);
  assert.match(refused.out, /mlx-lm/);
  assert.match(refused.out, /with --kv 16 it fits/);
  assert.equal(cli('Qwen3.8-27B', '--mac', '48', '--quant', '4', '--kv', '8', '--ctx', '8192').code, 0);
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
  // 다른 것은 입력 단어표 하나다: 카드에서는 시스템 메모리에 남고, 맥은 메모리가 하나라 같이 센다(unsloth Q4_K_M의 715,161,600 B)
  assert.ok(Math.abs((mac.used - mac.reserve) - (card.used - card.reserve) - 715161600 / 1024 ** 3) < 1e-9, `${mac.used - mac.reserve} ${card.used - card.reserve}`);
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
  assert.ok(m4.promptTableGB > 12 && m5.promptTableGB > 3 && m5.promptTableGB < 3.1, JSON.stringify([m4, m5]));
  assert.ok(m4.breakdown.overheadGB > m4.promptTableGB); // 표는 overhead 안에 든다 — 분해의 합은 그대로 usedGB
  assert.equal(m5.memoryGB, 48);
  assert.match(m5.hardware, /M5 Pro/);
  assert.equal(cli('Qwen3.8-27B', '--mac', 'M9 48').code, 2);
  const tight = cli('Qwen3.8-27B', '--mac', '36', '--quant', '4', '--ctx', '131072');
  assert.equal(tight.code, 1, tight.out);
  assert.match(tight.out, /--prefill-step-size 512/);
  assert.match(tight.out, /M5/);
});

test('CLI: for an M5 the answer names the MLX version it assumes and what an older one needs', () => {
  const ask = (mac, ctx) => cli('Qwen3.8-27B', '--mac', mac, '--quant', '4', '--ctx', ctx).out;
  const old = simulate(row('Qwen 3.8 27B'), 64, 131072, { weightBpw: 4, kvBits: 16 }).used.toFixed(1);
  assert.ok(ask('M5 Max 64', '131072').includes(`(for macOS 26.2 and MLX 0.32.5 or later; older versions need ${old} GB)`), ask('M5 Max 64', '131072'));
  assert.doesNotMatch(ask('M5 Max 64', '4096'), /older versions/);
  assert.doesNotMatch(ask('M4 Max 64', '131072'), /older versions/);
});

test('the premise says which chip was counted', () => {
  const ids = (chip, ctx, kvBits = 16, name = 'Qwen 3.8 27B') => (simulate(row(name), appleDevice(64, { chip }), ctx, { weightBpw: 4, kvBits }).structuralAssumptions || []).map((a) => a.id).filter((id) => id.startsWith('mlx'));
  assert.deepEqual(ids(undefined, 131072), ['mlx-prompt-score-table']);
  assert.deepEqual(ids('M4 Max', 131072), ['mlx-prompt-score-table']);
  assert.deepEqual(ids('M5 Max', 131072), ['mlx-short-step-score-table']);
  assert.deepEqual(ids('M5 Max', 32768), ['mlx-short-step-score-table']); // 표가 1 GiB보다 작아도, 옛 MLX에서는 3 GiB라고 말한다
  assert.deepEqual(ids('M5 Max', 131072, 8), ['mlx-prompt-score-table']);
  assert.deepEqual(ids('M5 Max', 131072, 16, 'Gemma 4 e2b'), ['mlx-prompt-score-table']); // 헤드가 8개라 2,048토큰 묶음도 빠른 길에 못 든다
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
  // M5는 512토큰부터 표 없이 읽으니 묶음을 512로 줄여도 달라지지 않는다
  assert.notEqual(suggestFix(m, appleDevice(24, { chip: 'M5' }), 131072, q).kind, 'step');
  assert.equal(suggestFix(m, 16, 131072, { weightBpw: 4, kvBits: 16 }).kind, 'ram');
});

test('chip names from the system or from the user', () => {
  assert.equal(appleChipName('Apple M5 Max'), 'M5 Max');
  assert.equal(appleChipName('m3 ultra'), 'M3 Ultra');
  assert.equal(appleChipName('Apple M6 Pro'), 'M6'); // 아직 목록에 없는 등급은 같은 세대로
  for (const x of ['M9', 'Intel(R) Core(TM) i7', '', null, 'M5 Maxi']) assert.equal(appleChipName(x), null, String(x));
});

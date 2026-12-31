// 2.26.0 출시 전 교차 검토(다른 계열 모델)가 찾은 틀린 답 — 고치기 전에 하나씩 실패하는 것을 보고 넣었다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcMaxContext, combineGpus, expertLayers, ggufTensorSizes, gpuDevice, hfBuildFor, modelFromHfRepo, parseHfConfig,
  readRamSplit, simulate, simulateOffload, simulateStack,
} from '../engine.js';
import { ggufHead } from './fixtures/gguf-head.mjs';

const GiB = 1024 ** 3;
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const card = (name, env = 'linux-headless') => gpuDevice(GPUS.find((g) => g.name === name), env);
const Q4 = GPU_QUANTS.find((q) => q.tier === 'Q4_K_M').bpw;
const F16 = { weightBpw: Q4, kvBits: 16 };

// ggml-org/Qwen3.8-Flash-Next-GGUF@77ee938b, NVFP4 두 조각의 머리글을 텐서별로 더한 값(2026-12-31):
// 전문가 67,948,314,624 B · 카드에 남는 나머지 8,755,105,280 B(대부분 16비트) · 토큰 임베딩 675,430,400 B · 표 51,200,245,764 B
const NVFP4 = { bytes: 10945824 + 128579191296, tableBytes: 51200245764 };
const flashNvfp4 = (extra = {}) => modelFromHfRepo({ id: 'ggml-org/Qwen3.8-Flash-Next-GGUF', builds: { kind: 'gguf', baseId: 'Qwen/Qwen3.8-Flash-Next', files: { NVFP4: { ...NVFP4, ...extra } } } });

test('a file that keeps its other tensors at 16-bit is not offered to a card they do not fit', () => {
  const model = flashNvfp4();
  const { weightBpw } = hfBuildFor(model, 'NVFP4', card('RTX 4060'));
  const s = simulateOffload(model, card('RTX 4060'), 8192, { weightBpw, kvBits: 16 }, { systemRamGB: 96 });
  assert.equal(s.verdict, 'no');
  assert.equal(s.reason, 'card');
  assert.ok(s.cardWeightsGB * GiB >= 8755105280, `${s.cardWeightsGB} GiB`);
  assert.equal(simulateOffload(model, card('RTX 3060 12GB'), 8192, { weightBpw, kvBits: 16 }, { systemRamGB: 96 }).verdict, 'yes');
});

test('the split read from the file header replaces the bound', () => {
  // 3개 텐서 × 48층: 층마다 67,948,314,624 / 48 = 1,415,589,888 B, 한 텐서 471,859,200 B
  const split = [8755105280, 471863296, 675430400, [1415589888, 48]];
  const model = flashNvfp4({ ramSplit: split });
  const { weightBpw } = hfBuildFor(model, 'NVFP4', card('RTX 3060 12GB'));
  const s = simulateOffload(model, card('RTX 3060 12GB'), 8192, { weightBpw, kvBits: 16 }, { systemRamGB: 96, layers: 48 });
  assert.ok(Math.abs(s.cardWeightsGB * GiB - split[0]) < 1, `${s.cardWeightsGB * GiB}`);
  // 표준 이름의 파일도 같다: 나머지가 상한(9.5비트)보다 작으면 더 작은 카드에 들어간다
  const files = { Q4_K_M: { bytes: 119599030080, tableBytes: 35200168960, ramSplit: row('Qwen3.8-Flash-Next').ggufRamSplit.Q4_K_M.counted } };
  const q4 = modelFromHfRepo({ id: 'bartowski/Qwen3.8-Flash-Next-GGUF', builds: { kind: 'gguf', baseId: 'Qwen/Qwen3.8-Flash-Next', files } });
  assert.equal(simulateOffload(q4, card('RTX 4060'), 8192, F16, { systemRamGB: 96, layers: 48 }).cardWeightsGB, simulateOffload(row('Qwen3.8-Flash-Next'), card('RTX 4060'), 8192, F16, { layers: 48 }).cardWeightsGB);
});

const gguf = (tensors, { strings: tokens = 3 } = {}) => ggufHead({ values: { block_count: 4 }, tokens, tensors });

test('tensor sizes are read from the offsets in a GGUF header, whatever their format; a cut header gives nothing', () => {
  const list = [['token_embd.weight', [64, 100], 8, 6400], ['blk.0.attn_q.weight', [64, 64], 99, 4096], ['output.weight', [64, 100], 1, 12800]];
  const { head, size } = gguf(list, { strings: 2000 });
  assert.deepEqual(ggufTensorSizes(head, size), list.map(([name, , , bytes]) => ({ name, bytes: Math.ceil(bytes / 32) * 32 })));
  for (const cut of [3, 20, 200, head.length - 5]) assert.equal(ggufTensorSizes(head.subarray(0, cut), size), null, String(cut));
  assert.equal(ggufTensorSizes(new TextEncoder().encode('<html>not a model</html>'), 100), null);
});

test('the split of a file: experts and the token embedding in RAM, the rest on the card, a draft block on neither', () => {
  const model = { name: 'toy', totalParams: 1, layerCount: 3, hiddenSize: 64, experts: { count: 4, used: 2, width: 32, first: 1 } };
  const part = (head, size) => ({ head, size });
  const one = gguf([['token_embd.weight', [64, 100], 8, 6400], ['per_layer_token_embd.weight', [64, 1000], 8, 64000], ['blk.0.ffn_up.weight', [64, 64], 8, 4096], ['output.weight', [64, 100], 1, 12800]]);
  const two = gguf([
    ...[1, 2, 3].flatMap((i) => [[`blk.${i}.ffn_up_exps.weight`, [64, 32, 4], 8, 8192], [`blk.${i}.ffn_down_exps.weight`, [32, 64, 4], 8, i === 2 ? 16384 : 8192], [`blk.${i}.ffn_gate_exps.weight`, [64, 32, 4], 8, 8192], [`blk.${i}.attn_q.weight`, [64, 64], 1, 4096]]),
  ]);
  const got = readRamSplit(model, [part(one.head, one.size), part(two.head, two.size)]);
  // [카드에 남는 나머지: 0층 4,096 + 출력 12,800 + 1·2층 어텐션 4,096 × 2 · 가장 큰 전문가 텐서 · 토큰 임베딩 · 전문가 층 크기(1층 24,576 · 2층 32,768)]
  assert.deepEqual(got, { ramSplit: [25088, 16384, 6400, [24576, 1, 32768, 1]], tableBytes: 64000 });
  // 출력층이 따로 없으면 토큰 임베딩은 카드에도 올라간다
  const tied = gguf([['token_embd.weight', [64, 100], 8, 6400], ['blk.0.ffn_up.weight', [64, 64], 8, 4096]]);
  assert.deepEqual(readRamSplit(model, [part(tied.head, tied.size), part(two.head, two.size)]).ramSplit, [18688, 16384, 6400, [24576, 1, 32768, 1]]);
  assert.equal(readRamSplit(model, [part(one.head.subarray(0, 100), one.size), part(two.head, two.size)]), null);
  assert.equal(readRamSplit(model, [part(one.head, one.size)]), null); // 전문가 텐서가 없다 — 다른 이름을 쓰는 파일
});

test('a safetensors build is never offered with a llama.cpp command', () => {
  // nvidia/Qwen3.6-35B-A3B-NVFP4 — vLLM · SGLang용
  const model = modelFromHfRepo({ id: 'nvidia/Qwen3.6-35B-A3B-NVFP4', builds: { kind: 'safetensors', baseId: 'Qwen/Qwen3.6-35B-A3B', files: { NVFP4: { bytes: 23424338320 } } } });
  const { weightBpw } = hfBuildFor(model, null, card('RTX 4060'));
  assert.equal(simulate(model, card('RTX 4060'), 8192, { weightBpw, kvBits: 16 }).verdict, 'no');
  assert.equal(simulateOffload(model, card('RTX 4060'), 8192, { weightBpw, kvBits: 16 }, { systemRamGB: 32 }), null);
});

test('a chosen number of layers must be a whole number the model has; none moved is the card alone', () => {
  const m = row('Qwen 3.6 35B-A3B');
  const at = (layers) => simulateOffload(m, card('RTX 4090'), 8192, { weightBpw: Q4, kvBits: 8 }, { systemRamGB: 64, layers });
  for (const bad of [1.5, -1, 41, NaN, '3']) assert.throws(() => at(bad), /layers must be a whole number from 0 to 40/, String(bad));
  const none = at(0);
  assert.equal(none.cpuMoe, 0);
  assert.ok(Math.abs(none.cardUsedGB - simulate(m, card('RTX 4090'), 8192, { weightBpw: Q4, kvBits: 8 }).used) < 1e-9);
  assert.equal(at(40).cpuMoe, 40);
});

test('a lookup table as large as its file is not believed', () => {
  const files = { Q4_K_M: { bytes: 34e9, tableBytes: 40e9 } };
  const model = modelFromHfRepo({ id: 'someone/Qwen4-35B-A3B-GGUF', builds: { kind: 'gguf', baseId: 'Qwen/Qwen4-35B-A3B', files } });
  const s = simulate(model, card('RTX 4060'), 8192, F16);
  assert.ok(s.param > 5, `${s.param}`); // 못 믿을 값이면 목록 행의 크기로 센다
  assert.equal(s.verdict, 'no');
  // 표준 이름이 아닌 단계는 크기를 모르는 것과 같다
  const odd = modelFromHfRepo({ id: 'someone/Qwen4-35B-A3B-GGUF', builds: { kind: 'gguf', baseId: 'Qwen/Qwen4-35B-A3B', files: { Q4_K_XL: { bytes: 34e9, tableBytes: 34e9 } } } });
  assert.throws(() => hfBuildFor(odd, 'Q4_K_XL', card('RTX 4060')), { code: 'table_size_unknown' });
});

const official = (n) => JSON.parse(readFileSync(new URL(`./fixtures/google__gemma-4-${n}-it.config.json`, import.meta.url), 'utf8'));
test('a derived model keeps its own context limit, and a repeated-layer config is not taken for the plain one', () => {
  const raw = official('E2B');
  const text = (change) => ({ ...raw, text_config: { ...raw.text_config, ...change } });
  const read = (config) => parseHfConfig('someone/gemma-4-E2B-short', config, 5123178051 * 2);
  assert.equal(read(raw).maxContext, 131072);
  const short = read(text({ max_position_embeddings: 4096 }));
  assert.equal(short.maxContext, 4096);
  assert.equal(simulate(short, 64, 65536, { weightBpw: 8, kvBits: 16 }).ctx, 4096);
  assert.throws(() => read(text({ num_loops: 2 })));
  assert.throws(() => read({ ...raw, cross_attention_layers: [3] }), /cross-attention/);
});

test('a model without a finite context limit still gets a longest context', () => {
  const m = { ...row('Qwen 3.8 27B') };
  const limited = calcMaxContext({ ...m, maxContext: 2 ** 40 }, 64, { weightBpw: 4, kvBits: 16 });
  assert.ok(limited > 100000 && limited < 1e6, String(limited));
  for (const maxContext of [Infinity, undefined]) {
    assert.equal(calcMaxContext({ ...m, maxContext }, 64, { weightBpw: 4, kvBits: 16 }), limited, String(maxContext));
    assert.equal(simulate({ ...m, maxContext }, 64, 2048, { weightBpw: 4, kvBits: 16 }).maxContext, limited, String(maxContext));
  }
});

test('the MLX size factors belong to Macs: two graphics cards count the precision that was asked for', () => {
  // 2.25.0: 7.24 GiB, fits. 2.26.0 검토본은 MLX 파일의 1.39배를 카드에도 곱해 8.05 GiB "안 맞음"이라고 했다
  const two = combineGpus([GPUS.find((g) => g.name === 'GTX 1650'), GPUS.find((g) => g.name === 'GTX 1650')], 'linux-headless');
  const one = { model: row('Gemma-3-1B-it'), ctx: 16384, weightBpw: 8, kvBits: 16 };
  const s = simulateStack([one, one], two);
  assert.ok(Math.abs(s.param - (2 * row('Gemma-3-1B-it').totalParams * 1e9) / GiB) < 1e-9, `${s.param}`);
  assert.equal(s.verdict, 'yes');
  assert.ok(simulate(row('Gemma-3-1B-it'), 16, 8192, { weightBpw: 8, kvBits: 16 }).param > 1.3 * row('Gemma-3-1B-it').totalParams * 1e9 / GiB);
});

test('the longest context comes in two lengths: with room to spare, and at all', () => {
  for (const [name, device, q] of [
    ['Qwen 3.6 35B-A3B', card('RTX 4090'), F16], ['Qwen 3.8 27B', card('RTX 4090', 'windows-display'), F16], ['Gemma 4 31b', appleDevice(32), { weightBpw: 4, kvBits: 16 }],
    ['Llama-3.1-8B-Instruct', card('RTX 3060 8GB'), F16], ['gpt-oss-120b', card('RTX 4060'), F16], ['GLM-5.3', gpuDevice(GPUS.find((g) => g.name === '4× DGX Spark 128GB')), F16],
  ]) {
    const m = row(name);
    const { maxContext, maxContextTight, verdict } = simulate(m, device, 8192, q);
    assert.ok(maxContextTight >= maxContext, name);
    if (verdict === 'tight') assert.ok(maxContextTight >= 8192 && maxContext < 8192, `${name} ${maxContextTight}`);
    if (maxContextTight > 0) assert.notEqual(simulate(m, device, maxContextTight, q).verdict, 'no', name);
    if (maxContextTight < m.maxContext) assert.equal(simulate(m, device, maxContextTight + 1, q).verdict, 'no', name);
    assert.equal(maxContextTight, calcMaxContext(m, device, q, { tight: true }), name);
  }
});

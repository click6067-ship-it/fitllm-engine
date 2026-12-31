// 2026-12-29 추가 7종 — 행의 값이 pinned config·safetensors 수에서 나온 것인지, 그리고 같은 구조의 파생 레포를 붙여넣어도 같은 답인지.
// 픽스처 = 각 레포의 config.json 원문 + HF API safetensors 수 + 샤드 바이트 합(리비전 고정).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, MODELS, calcKVCache, calcLinearState, calcMaxContext, calcParamMemory, clusterKvModel, gpuDevice,
  parseHfConfig, simulate, simulateStack,
} from '../engine.js';

const FIX = JSON.parse(readFileSync(new URL('./fixtures/december-2026-model-configs.json', import.meta.url), 'utf8'));
const REFS = JSON.parse(readFileSync(new URL('./fixtures/gguf-file-sizes-2026-10-23.json', import.meta.url), 'utf8'));
const GIB = 1024 ** 3;
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const gpu = (name) => gpuDevice(GPUS.find((g) => g.name === name));
const bpw = (t) => GPU_QUANTS.find((q) => q.tier === t).bpw;
const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
const parse = (name, config = FIX[name].config, id = FIX[name].id) => {
  const { revision, parameters, shardBytes } = FIX[name];
  return parseHfConfig(id, config, shardBytes, { revision, safetensorsParameters: parameters, safetensorsTotal: sum(parameters) });
};
const withText = (name, patch) => {
  const c = structuredClone(FIX[name].config);
  Object.assign(c.text_config ?? c, patch);
  return c;
};

test('seven rows are appended after index 40, so existing ?m= links keep their model', () => {
  assert.equal(MODELS[40].name, 'Sarvam-105B-1711-BF16');
  assert.deepEqual(MODELS.slice(41, 48).map((m) => m.name), Object.keys(FIX));
});

test('stored parameters are the exact safetensors counts, and the official repo id resolves to the row', () => {
  for (const [name, { id, revision, parameters }] of Object.entries(FIX)) {
    const m = byName(name);
    assert.match(revision, /^[0-9a-f]{40}$/);
    assert.ok(m.aliases.includes(id), name);
    assert.equal(m.added, '2026-12-29');
    if (name === 'DeepSeek-V4.1-Flash-1214') assert.equal(m.totalParams, +(sum(parameters) / 1e9).toFixed(1));
    else assert.equal(m.totalParams, sum(parameters) / 1e9, name);
  }
});

test('each row equals what the parser derives from the pinned config', () => {
  const keys = ['layerCount', 'layerLoops', 'fullAttnLayers', 'globalAttnLayers', 'linearAttn', 'kvHeads', 'kvHeadDim', 'attnHeads', 'hiddenSize',
    'numExperts', 'expertsPerToken', 'indexerKeyDim', 'recurrentStateBytes', 'pleKind', 'compressedKv', 'engramParams', 'nativeFp4Params',
    'fp4ReleaseBytes', 'ggufFileBytes', 'ggufGpuResidentBytes', 'mtpLayerCount', 'maxContext', 'slidingWindow', 'slidingPattern'];
  for (const name of Object.keys(FIX)) {
    const parsed = parse(name);
    for (const k of keys) assert.deepEqual(parsed[k], byName(name)[k], `${name} ${k}`);
    assert.equal(Boolean(parsed.pleOffloadVerified), Boolean(byName(name).pleOffloadVerified), name);
    for (const device of ['RTX 4090', 'RTX 5090', 'RTX PRO 6000 96GB', 'DGX Spark 128GB']) {
      if (!GPUS.some((g) => g.name === device)) continue;
      const q = { weightBpw: bpw('Q4_K_M'), kvBits: 16 };
      assert.equal(simulate(parsed, gpu(device), 8192, q).verdict, simulate(byName(name), gpu(device), 8192, q).verdict, `${name} ${device}`);
    }
  }
});

test('DeepSeek-V4.1-Flash-1214 and Flint v1.1 answer exactly like the releases they share a config with', () => {
  const pick = ({ name, added, aliases, officialParams, fp4ReleaseBytes, desc, ...rest }) => rest;
  assert.deepEqual(pick(byName('DeepSeek-V4.1-Flash-1214')), pick(byName('DeepSeek-V4.1-Flash-1017')));
  assert.deepEqual(pick(byName('Flint v1.1')), pick(byName('Flint')));
});

test('KV by hand: every cached element, below and above the sliding window', () => {
  const kv = (name, ctx) => calcKVCache(byName(name), ctx, 16).totalBytes;
  for (const ctx of [512, 8192, 262144]) {
    // Qwen4: 풀어텐션 10층 × (K·V 2 × 2헤드 × 256 + 색인 K 원본·묶음 2 × 128)
    assert.equal(kv('Qwen4-35B-A3B', ctx), 10 * (2 * 2 * 256 + 2 * 128) * 2 * ctx);
    assert.equal(kv('Muse-Glimmer-1.5-30B', ctx), 2 * 2 * 2 * 128 * (13 * ctx + 39 * Math.min(ctx, 2048)));
    assert.equal(kv('MiniCPM5-15B-A2.5B', ctx), 28 * 2 * 2 * 128 * 2 * ctx);
    assert.equal(kv('Nanbeige4.3-3B', ctx), 22 * 2 * 2 * 8 * 128 * 2 * ctx); // 22층 × 2바퀴
    assert.equal(kv('Nemotron-Cascade-3-30B-A3B', ctx), 6 * 2 * 2 * 128 * 2 * ctx); // 52블록 중 어텐션 6
  }
  assert.equal([...FIX['Nemotron-Cascade-3-30B-A3B'].config.hybrid_override_pattern].filter((x) => x === '*').length, 6);
  assert.equal([...FIX['Nemotron-Cascade-3-30B-A3B'].config.hybrid_override_pattern].filter((x) => x === 'M').length, 23);
});

test('fixed recurrent state by hand: Mamba2 blocks and the Qwen4 n-gram convolution', () => {
  const c = FIX['Nemotron-Cascade-3-30B-A3B'].config;
  const inner = c.expand * c.hidden_size === c.mamba_num_heads * c.mamba_head_dim ? c.expand * c.hidden_size : c.mamba_num_heads * c.mamba_head_dim;
  assert.equal(inner, 4096);
  const mamba = 23 * ((c.conv_kernel - 1) * (inner + 2 * c.n_groups * c.ssm_state_size) + c.ssm_state_size * inner) * 4;
  assert.equal(calcLinearState(byName('Nemotron-Cascade-3-30B-A3B')).totalBytes, mamba);
  const t = FIX['Qwen4-35B-A3B'].config.text_config;
  const conv = (t.ple_conv_kernel_size - 1) * t.ngram_size * t.hc_count * t.hidden_size * 4;
  const deltaNet = 30 * ((16 * 128 * 2 + 32 * 128) * 4 * 2 + 32 * 128 * 128 * 4);
  assert.equal(calcLinearState(byName('Qwen4-35B-A3B')).totalBytes, deltaNet + conv);
  // 문맥 길이와 무관하고, 최대 문맥 예산에서도 같은 몫이 빠진다
  const m = byName('Nemotron-Cascade-3-30B-A3B');
  const q = { weightBpw: bpw('Q4_K_M'), kvBits: 16 };
  assert.equal(simulate(m, gpu('RTX 5090'), 1024, q).linearState, simulate(m, gpu('RTX 5090'), 65536, q).linearState);
  const { recurrentStateBytes: _omit, ...without } = m;
  assert.ok(calcMaxContext(without, gpu('RTX 5090'), q) > calcMaxContext(m, gpu('RTX 5090'), q));
});

test('max context and simulate agree at the boundary for the new KV and state terms', () => {
  const q = { weightBpw: bpw('Q4_K_M'), kvBits: 16 };
  for (const name of Object.keys(FIX)) {
    for (const device of GPUS.map((g) => gpuDevice(g))) {
      const m = byName(name);
      const max = calcMaxContext(m, device, q);
      if (max < 2 || max >= m.maxContext) continue;
      const limit = device.memoryGB * (1 - device.headroomRatio);
      const at = simulate(m, device, max, q);
      assert.ok(at.used <= limit + 1e-6, `${name} ${device.gpu.name}: ${at.used} > ${limit}`);
      assert.ok(simulate(m, device, max + 2, q).used > limit - 1e-3, `${name} ${device.gpu.name}: could go further`);
    }
  }
});

test('Qwen4 n-gram table: off the card on a discrete GPU, counted in full on unified memory and Mac', () => {
  const m = byName('Qwen4-35B-A3B');
  for (const [t, { bytes, fileBytes, perLayerTokenEmbdBytes }] of Object.entries(REFS.pleResidentMax[m.name])) {
    assert.equal(fileBytes - perLayerTokenEmbdBytes, bytes);
    const resident = calcParamMemory(m, bpw(t), gpu('RTX 5090')).totalGB * GIB;
    assert.ok(resident * 1.01 >= bytes, `${t}: ${resident} < ${bytes}`);
    if (m.ggufGpuResidentBytes[t]) {
      assert.equal(Math.round(resident), bytes, t);
      assert.ok(bytes > (m.totalParams - m.pleParams) * 1e9 * (bpw(t) / 8) * 1.01, `${t}: floor not needed`);
    }
  }
  const q = { weightBpw: bpw('Q4_K_M'), kvBits: 16 };
  const card = simulate(m, gpu('RTX 5090'), 8192, q);
  assert.equal(Math.round(card.pleOffloadGB * GIB), 14080315392); // 128 × 160,003,584 Q5_0 텐서 그대로
  assert.deepEqual(card.structuralAssumptions.map((a) => a.id), ['sparse-attention-index-keys', 'ngram-table-llamacpp-non-gpu-residency', 'mtp-ordinary-generation']);
  assert.doesNotMatch(JSON.stringify(card.structuralAssumptions), /Gemma/);
  const spark = simulate(m, gpu('DGX Spark 128GB'), 8192, q);
  assert.equal(Math.round(spark.param * GIB), m.ggufFileBytes.Q4_K_M);
  assert.equal(spark.pleOffloadGB, 0);
  assert.equal(simulate(m, 64, 8192, 4).param, (m.totalParams * 1e9 * 0.5) / GIB);
  // 같은 카드에 둘을 올려도 같은 몫
  assert.equal(simulateStack([{ model: m, ctx: 8192, ...q }], gpu('RTX 5090')).used, card.used);
});

test('GB10 clusters keep the single shared index key on every unit', () => {
  const two = GPUS.find((g) => g.clusterUnits === 2 || (g.clusterOf && g.count === 2));
  const m = clusterKvModel(byName('Qwen4-35B-A3B'), gpuDevice(two));
  assert.equal(m.indexerKeyDim, 512);
  assert.equal(m.kvHeads, 2);
});

test('Muse-Glimmer on a Mac counts the vision tower MLX builds leave in BF16', () => {
  const m = byName('Muse-Glimmer-1.5-30B');
  const published = { 4: 19514287992, 8: 33440982375 }; // mlx-community/…-MLX-4bit@1ede117a · netprojects/…-MLX-8bit@214f0e66
  for (const [bits, bytes] of Object.entries(published)) {
    const w = calcParamMemory(m, Number(bits), undefined).totalGB * GIB;
    assert.ok(w * 1.01 >= bytes && w <= bytes * 1.01, `${bits}bit ${w} vs ${bytes}`);
  }
});

test('the parser opens these structures only for the exact verified values', () => {
  const rejects = (name, patch, re) => assert.throws(() => parse(name, withText(name, patch), 'x/derived'), re, `${name} ${JSON.stringify(patch)}`);
  // Qwen4: 색인·n-gram·층 배치 중 하나라도 다르면 종래처럼 모르는 구조로 거부한다
  rejects('Qwen4-35B-A3B', { indexer_head_dim: 64 }, /구조를 알 수 없는/);
  rejects('Qwen4-35B-A3B', { indexer_compress_ratio: 8 }, /구조를 알 수 없는/);
  rejects('Qwen4-35B-A3B', { ple_layer_ids: [2, 6] }, /구조를 알 수 없는/);
  rejects('Qwen4-35B-A3B', { layer_types: Array(40).fill('linear_attention') }, /구조를 알 수 없는/);
  rejects('Qwen4-35B-A3B', { num_hidden_layers: 48 }, /구조를 알 수 없는/);
  // 래퍼와 본체 계열이 다르면 프로필을 쓰지 않는다
  assert.throws(() => parse('Qwen4-35B-A3B', { ...FIX['Qwen4-35B-A3B'].config, model_type: 'other' }, 'x/derived'), /구조를 알 수 없는/);
  // 모르는 키가 하나 더 있으면 검증된 구조라도 거부한다
  rejects('Qwen4-35B-A3B', { extra_attention_state: 1 }, /extra_attention_state/);
  rejects('Nanbeige4.3-3B', { num_loops: 3 }, /num_loops/);
  rejects('Nanbeige4.3-3B', { loop_loss_weights: [1, 1] }, /num_loops/);
  // the pinned config has no sliding window: counting only one pass of the declared layers would halve the KV (false "fits")
  rejects('Nanbeige4.3-3B', { sliding_window: 4096, layer_types: Array(22).fill('sliding_attention') }, /num_loops/);
  rejects('Nemotron-Cascade-3-30B-A3B', { hybrid_override_pattern: 'M'.repeat(52) }, /Mamba\/SSM/);
  rejects('Nemotron-Cascade-3-30B-A3B', { ssm_state_size: 64 }, /Mamba\/SSM/);
  rejects('Nemotron-Cascade-3-30B-A3B', { layers_block_type: ['mamba'] }, /Mamba\/SSM/);
  rejects('Flint v1.1', { no_rope_layer_indices: [49] }, /no_rope_layer_indices/);
  rejects('MiniCPM5-15B-A2.5B', { use_gated_attention: 'yes' }, /use_gated_attention/);
  rejects('Muse-Glimmer-1.5-30B', { layer_rope_theta: [0] }, /layer_rope_theta/);
  // 계열 키는 다른 계열에서 여전히 모르는 키다
  assert.throws(() => parse('Flint v1.1', { ...FIX['Flint v1.1'].config, model_type: 'llama' }, 'x/derived'), /no_rope_layer_indices/);
  assert.throws(() => parse('MiniCPM5-15B-A2.5B', { ...FIX['MiniCPM5-15B-A2.5B'].config, model_type: 'llama' }, 'x/derived'), /use_gated_attention/);
});

test('a pasted Qwen4 derivative loses the n-gram deduction when its checkpoint cannot hold the declared body', () => {
  const { revision, config } = FIX['Qwen4-35B-A3B'];
  const small = 40e9; // 표 20.48B를 빼면 본체(약 34B)가 들어갈 자리가 없다
  const m = parseHfConfig('x/qwen4-shrunk', config, small * 2, { revision, safetensorsParameters: { BF16: small }, safetensorsTotal: small });
  assert.equal(m.pleOffloadVerified, false);
  assert.equal(simulate(m, gpu('RTX 5090'), 8192, { weightBpw: bpw('Q4_K_M'), kvBits: 16 }).pleOffloadGB, 0);
});

test('a renamed repo with the same tensors gets the catalog row\'s Mac size correction', () => {
  const row = byName('Muse-Glimmer-1.5-30B');
  const copy = parse('Muse-Glimmer-1.5-30B', undefined, 'someone/renamed-checkpoint');
  assert.notEqual(copy.name, row.name);
  for (const bits of [4, 8, 16]) {
    const want = simulate(row, 32, 131072, { weightBpw: bits, kvBits: 16 });
    const got = simulate(copy, 32, 131072, { weightBpw: bits, kvBits: 16 });
    assert.ok(got.used >= want.used && got.used - want.used < 0.1, `${bits}-bit ${got.used} vs ${want.used}`); // 붙여넣은 모델은 파라미터를 0.1B로 올림한다
    assert.equal(got.verdict, want.verdict, `${bits}-bit`);
  }
});

test('Qwen4 with another n-gram table padding is not treated as the verified structure', () => {
  assert.equal(FIX['Qwen4-35B-A3B'].config.text_config.make_ngram_vocab_size_divisible_by, 512);
  assert.throws(() => parse('Qwen4-35B-A3B', withText('Qwen4-35B-A3B', { make_ngram_vocab_size_divisible_by: 1 << 28 })));
});

test('CLI: an official Hugging Face link resolves to the catalog row, and the download size is the whole file', () => {
  const run = (...args) => spawnSync(process.execPath, [new URL('../bin/fitllm.mjs', import.meta.url).pathname, ...args], { encoding: 'utf8' });
  const link = run('https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B', '--gpu', 'RTX 5090');
  assert.equal(link.status, 0, link.stderr);
  assert.match(link.stdout, /Nemotron-Cascade-3-30B-A3B on RTX 5090/);
  const qwen = run('Qwen4-35B-A3B', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M');
  assert.equal(qwen.status, 1);
  assert.match(qwen.stdout, /checked before a ~34\.\d GB download/);
});

// 데이터셋 설명은 엔진이 다는 전제에서 만든다 — 2.26.0 준비판은 Hy4.1-flash 줄에 "undefined sparse-attention layers"라고 적었다.
test('census README names every model that carries a table or index-key premise, with its numbers', () => {
  const readme = readFileSync(new URL('../census/README.md', import.meta.url), 'utf8');
  assert.doesNotMatch(readme, /undefined|NaN|\[object/);
  const card = gpuDevice(GPUS.find((g) => g.name === 'RTX 4090'));
  const carrying = (id) => LOCAL_MODELS.filter((m) => simulate(m, card, 8192, { weightBpw: 4.8944, kvBits: 16 }).structuralAssumptions?.some((a) => a.id === id));
  const line = (id) => readme.split('\n').find((l) => l.startsWith(`- **Structural premise disclosed — \`${id}\`**`)) ?? '';
  for (const m of carrying('sparse-attention-index-keys')) assert.ok(line('sparse-attention-index-keys').includes(`\`${m.name}\` (${m.indexerLayers ?? m.fullAttnLayers} layers)`), m.name);
  for (const m of carrying('ngram-table-llamacpp-non-gpu-residency')) assert.ok(line('ngram-table-llamacpp-non-gpu-residency').includes(`\`${m.name}\` (${m.pleParams}B of ${m.totalParams}B parameters; `), m.name);
});

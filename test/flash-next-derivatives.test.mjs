// Qwen3.8-Flash-Next 개조판 링크 — 2026-12-31 내려받기 상위 60개 GGUF 저장소 가운데 둘이 이 모델의 개조판인데(각각 300만 회 넘음) "모르는 구조"로 끝났다.
// 구조 값이 공식 config와 전부 같을 때만 목록의 그 모델로 답한다. 픽스처 = 공식 config.json 원문(day0 감시와 같은 파일) · 아래 수 = HF API safetensors 수(@812d96e10a0dd82b69d749e68693698cf6c36daa).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcKVCache, calcLinearState, gpuDevice, modelFromHfRepo, parseHfConfig, simulate, simulateOffload } from '../engine.js';

const FIX = {
  revision: '812d96e10a0dd82b69d749e68693698cf6c36daa', parameters: { BF16: 179999981424, I64: 35 }, shardBytes: 360000363614,
  config: JSON.parse(readFileSync(new URL('./fixtures/day0/qwen3.8-flash-next.config.json', import.meta.url), 'utf8')),
};
const ROW = LOCAL_MODELS.find((m) => m.name === 'Qwen3.8-Flash-Next');
const gpu = (name) => gpuDevice(GPUS.find((g) => g.name === name));
const Q4 = { weightBpw: GPU_QUANTS.find((q) => q.tier === 'Q4_K_M').bpw, kvBits: 16 };
const total = Object.values(FIX.parameters).reduce((a, b) => a + b, 0);
const evidence = { revision: FIX.revision, safetensorsParameters: FIX.parameters, safetensorsTotal: total };
const parse = (config = FIX.config, id = 'someone/flash-next-tune') => parseHfConfig(id, config, FIX.shardBytes, evidence);
const change = (patch) => ({ ...FIX.config, text_config: { ...FIX.config.text_config, ...patch } });

test('구조 값이 공식 config와 같은 저장소는 목록의 모델과 같은 답을 받는다', () => {
  const m = parse();
  for (const k of ['layerCount', 'fullAttnLayers', 'linearAttn', 'kvHeads', 'kvHeadDim', 'attnHeads', 'hiddenSize', 'numExperts', 'expertsPerToken', 'indexerKeyDim', 'recurrentStateBytes', 'pleKind', 'ggufFileBytes', 'ggufGpuResidentBytes', 'mtpLayerCount', 'maxContext']) {
    assert.deepEqual(m[k], ROW[k], k);
  }
  assert.equal(calcKVCache(m, 131072, 16).totalGB, calcKVCache(ROW, 131072, 16).totalGB);
  assert.equal(calcLinearState(m).totalBytes, calcLinearState(ROW).totalBytes);
  for (const [device, q] of [[gpu('RTX 4090'), Q4], [gpu('RTX PRO 6000 Blackwell'), Q4], [gpu('DGX Spark 128GB'), Q4], [appleDevice(128), { weightBpw: 4, kvBits: 16 }]]) {
    const [a, b] = [simulate(m, device, 8192, q), simulate(ROW, device, 8192, q)];
    assert.equal(a.verdict, b.verdict);
    assert.ok(Math.abs(a.used - b.used) < 0.02, `${a.used} vs ${b.used}`);
  }
  // 전문가 층을 RAM에 두는 답도 나온다(파일을 모르니 카드 쪽은 상한으로 센다)
  assert.equal(simulateOffload(m, gpu('RTX 4060 Ti 16GB'), 8192, Q4, { systemRamGB: 128 }).verdict, 'yes');
});

test('구조 값이 하나라도 다르면 예전처럼 모르는 구조로 거부한다', () => {
  for (const patch of [{ indexer_head_dim: 64 }, { indexer_compress_ratio: 8 }, { ple_layer_ids: [2, 6] }, { ngram_vocab_size_base: 10000000 }, { linear_num_value_heads: 32 },
    { layer_types: Array(48).fill('linear_attention') }, { num_hidden_layers: 40 }, { hidden_size: 2048 }, { hc_lowrank: 640 }, { extra_attention_state: 1 }]) {
    assert.throws(() => parse(change(patch)), undefined, JSON.stringify(patch));
  }
  assert.throws(() => parse({ ...FIX.config, model_type: 'other', text_config: { ...FIX.config.text_config, model_type: 'other_text' } }));
});

// 저장소 두 곳의 실제 값(2026-12-31, 파일 바이트와 HF가 머리글에서 센 파라미터 수)
const repo = (id, baseId, paramCount, files, base) => modelFromHfRepo({
  id, builds: { kind: 'gguf', baseId, paramCount, files: Object.fromEntries(Object.entries(files).map(([t, [bytes, tableBytes]]) => [t, { bytes, names: [`${t}.gguf`], tableBytes }])) }, base,
});

test('개조판의 GGUF 저장소: 원본 개조판의 구조가 공식과 같으면 그 파일 크기로 답한다', () => {
  // ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF@fee88f678e715e18089c2587d20e644d33014756 — 둘째 조각이 n-gram 표
  const m = repo('ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF', 'ukisai/Swift-Qwen3.8-Flash-Next', 176943899520, { IQ3_S: [44900816736 + 38842920384, 38842920384] },
    { id: 'ukisai/Swift-Qwen3.8-Flash-Next', config: FIX.config, totalSize: FIX.shardBytes, parameterEvidence: evidence });
  assert.equal(m.layerCount, 48);
  assert.equal(m.builds.files.IQ3_S.bytes, 83743737120);
});

test('표를 따로 둔 저장소: 파라미터 수가 원본에서 표만큼 적은 것은 같은 모델이다', () => {
  // agentionai/Qwen3.8-Flash-Next-Gyro-GGUF@fb2330c27fa946dceee90ed146ce02fac5f18790 — HF는 표가 없는 파일(-noPLE)을 먼저 읽어 125,743,653,760개로 센다
  //   = 본체 176,943,899,520 − 표 51,200,245,760
  const files = { TQ2_0: [91965774272, 91965774272 - 37565512928] };
  assert.equal(repo('agentionai/Qwen3.8-Flash-Next-Gyro-GGUF', 'Qwen/Qwen3.8-Flash-Next', 125743653760, files).builds.files.TQ2_0.bytes, 91965774272);
  // 표가 없는 모델은 그만큼 적으면 여전히 다른 모델이다
  assert.throws(() => repo('x/other', 'Qwen/Qwen3.8-Flash-Next', 100000000000, files), /parameter count differs/);
  assert.throws(() => repo('x/other', 'openai/gpt-oss-120b', 60000000000, { Q4_K_M: [62768723552] }), /parameter count differs/);
});

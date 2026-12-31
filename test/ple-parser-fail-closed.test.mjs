// PLE(Per-Layer Embeddings) 파서 fail-closed — 2.15.0 public port (private docs/plans/2026-09-05-ple-parser-fail-closed.md).
//
// 배경: 정확한 gemma4_text config가 hidden_size_per_layer_input을 부풀리면 종래 파서(2.14.1)는 교차검증 없이
// pleOffloadVerified=true를 주어 GPU 가중치를 최대 99% 차감했다(거짓 fits). 이 파일은 그 구멍(RED)과
// 공식 pinned Gemma 4 e2b/e4b 수치의 불변(보존)을 함께 고정한다. 기대값은 전부 손계산·pinned 리터럴이다.
//
// pinned 공식 출처(2026-09-05, 무자격 공개 fetch — 테스트는 네트워크를 쓰지 않는다):
//   google/gemma-4-E2B-it @ 3e22461f65e89153144f8adb70e3b8c2cc9845a7 config.json
//     sha256 1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330 · safetensors BF16 5,123,178,051 params
//   google/gemma-4-E4B-it @ ee0ef6023621cff504d758262d4e04895a5af4a2 config.json
//     sha256 33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4 · safetensors BF16 7,996,156,490 params
//   PLE 텐서 형상 [vocab_size_per_layer_input, num_hidden_layers × hidden_size_per_layer_input]:
//     transformers@4177486a9f199bd7be520eff14431071d5d41ec5 src/transformers/models/gemma4/configuration_gemma4.py
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import {
  GPUS, LOCAL_MODELS, calcMaxContext, calcParamMemory, gpuDevice,
  parseHfConfig, simulate, simulateStack, structuralAssumptions,
} from '../engine.js';

const PINNED = {
  E2B: { sha256: '1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330', params: 5123178051 },
  E4B: { sha256: '33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4', params: 7996156490 },
};
// 현재 미지 구조 키 정책(STRUCTURAL_KEY_RE)이 거부하는 공식 text_config 키. 이 정책은 이 작업의 범위 밖이라
// 전체 공식 파일은 기존 거부를 그대로 유지하고, 파서가 받는 부분집합으로 PLE 수치를 검사한다.
const REJECTED_BY_KEY_POLICY = [
  'attention_k_eq_v', 'enable_moe_block', 'expert_intermediate_size', 'num_global_key_value_heads',
  'num_kv_shared_layers', 'top_k_experts', 'use_bidirectional_attention',
];
const FULL_OFFICIAL_REJECTION =
  '구조를 알 수 없는 config 필드(attention_k_eq_v, enable_moe_block, expert_intermediate_size, num_global_key_value_heads 외 3개)가 있어 계산하지 않아요'; // 2.26.0: eoa_token_index는 토큰 번호라 빠졌다
const PLE_PREMISE_ID = 'ple-llamacpp-non-gpu-residency';
const PLE_STATEMENT = 'GPU weight memory excludes the verified Gemma 4 PLE tensors only because the pinned llama.cpp/GGUF path assigns the per_layer_token_embd input-layer tensor to CPU/host buffers instead of accelerator memory; that host memory is not budgeted here, and a runtime that loads PLE onto the accelerator invalidates this estimate.';

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const officialBytes = (n) => readFileSync(new URL(`./fixtures/google__gemma-4-${n}-it.config.json`, import.meta.url));
const officialConfig = (n) => JSON.parse(officialBytes(n).toString('utf8'));
const subset = (n) => Object.fromEntries(
  Object.entries(officialConfig(n).text_config).filter(([k]) => !REJECTED_BY_KEY_POLICY.includes(k))
);
const checkpointBytes = (n) => PINNED[n].params * 2; // 단일 BF16 model.safetensors
const gpu = (name, env) => gpuDevice(GPUS.find((g) => g.name === name), env);
const gpu3060 = gpu('RTX 3060 8GB', 'linux-headless');
const gpu4090 = gpu('RTX 4090');
const FP16 = { weightBpw: 16, kvBits: 16 };
const fullWeightsGB = (model) => (model.totalParams * 1e9 * 2) / 1024 ** 3;
// vitest toBeCloseTo(expected, digits) == |actual − expected| < 10^−digits / 2
const close = (actual, expected, digits, label = '') =>
  assert.ok(Math.abs(actual - expected) < 10 ** -digits / 2, `${label} ${actual} ≉ ${expected} (${digits} digits)`);
const matchObject = (actual, expected, label = '') => {
  for (const [key, value] of Object.entries(expected)) assert.deepEqual(actual[key], value, `${label} ${key}`);
};

// 다섯 계산 표면 전부에서 "전체 가중치 상주 · pleOffloadGB 0 · PLE 전제 없음"을 단언한다.
// 기준은 같은 모델에서 PLE 메타데이터를 아예 지운 사본 — 값이 그 사본과 같아야 한다.
function expectFullResidency(model, label = '') {
  const full = fullWeightsGB(model);
  const reference = { ...model, pleParams: undefined, pleOffloadVerified: false };
  assert.equal(model.pleOffloadVerified, false, `${label} pleOffloadVerified`);
  const sim = simulate(model, gpu3060, 8192, FP16);
  close(sim.param, full, 6, `${label} simulate.param`);
  assert.equal(sim.pleOffloadGB, 0, `${label} pleOffloadGB`);
  assert.equal(sim.structuralAssumptions, undefined, `${label} structuralAssumptions`);
  assert.equal(sim.used, simulate(reference, gpu3060, 8192, FP16).used, `${label} used`);
  close(calcParamMemory(model, 16, gpu3060).totalGB, full, 6, `${label} calcParamMemory`);
  assert.deepEqual(structuralAssumptions(model, gpu3060), [], `${label} structuralAssumptions()`);
  assert.equal(calcMaxContext(model, gpu3060, FP16), calcMaxContext(reference, gpu3060, FP16), `${label} calcMaxContext`);
  const stack = simulateStack([{ model, ctx: 8192, weightBpw: 16, kvBits: 16 }], gpu3060);
  const referenceStack = simulateStack([{ model: reference, ctx: 8192, weightBpw: 16, kvBits: 16 }], gpu3060);
  close(stack.param, full, 6, `${label} simulateStack.param`);
  assert.equal(stack.used, referenceStack.used, `${label} stack.used`);
  assert.equal(stack.structuralAssumptions, undefined, `${label} stack.structuralAssumptions`);
  assert.equal(stack.parts[0].structuralAssumptions, undefined, `${label} stack.parts[0].structuralAssumptions`);
  return sim;
}

test('RED: inflated hidden_size_per_layer_input on an exact gemma4_text config fails closed on every calculation surface', () => {
  // 기준 엔진(2.14.1): h=552 → pleParams 5.065, verified true, RTX 3060 8GB FP16 param 0.0652, verdict yes.
  for (const [h, declaredPle] of [[552, 5.065], [512, 4.698]]) {
    const hostile = parseHfConfig('google/gemma-4-E2B-it', { ...subset('E2B'), hidden_size_per_layer_input: h }, checkpointBytes('E2B'));
    assert.equal(hostile.totalParams, 5.1);
    assert.equal(hostile.pleParams, declaredPle); // 선언값은 메타데이터로 남는다
    const sim = expectFullResidency(hostile, `h=${h}`);
    close(sim.param, 9.4995, 4, `h=${h} param`); // 5.1e9 × 2 B / 1024³ — 전체 가중치
    assert.equal(sim.verdict, 'no'); // 8GB 카드에 FP16 5.1B는 들어가지 않는다
  }
});

test('pinned official E2B/E4B configs keep the baseline outputs, the full official file is the catalog row, one changed value keeps the rejection, and wrapper resolution follows the text body', () => {
  const expected = {
    E2B: {
      totalParams: 5.1, pleParams: 2.349, layerCount: 35, kvHeads: 1, globalAttnLayers: 7, slidingPattern: '4:1',
      // 2.26.0 손계산: 5.1241 + KV 0.123 + 배치 칸 512 × 28층 × 1,024 B = 0.0137 + 계산 버퍼 실측선 543 MiB + 8,192칸 × 2,048 B + 64 MiB = 0.6084 + reserve 0.6 = 6.4693
      //   (2.25.0까지는 어휘 식 0.5684 + 마스크 0.0078 = 0.5762 — llama.cpp 자신의 값은 test/llamacpp-own-numbers.test.mjs)
      //   최대 문맥: 8 × 0.95 − 5.1241 − 607 MiB 0.5928 − 0.6 = 1.2831 GiB → 지역 28층 1,024칸 0.0273을 뺀 뒤 토큰당 전역 7층 × 2,048 + 버퍼 2,048 = 16,384 B
      //   → 82,302칸, llama.cpp가 잡는 256칸 단위로 내리면 82,176. 이 부분집합 config에는 num_kv_shared_layers가 없어서(전체 파일은 거부) 전 층이 캐시를 갖는다
      gpu3060: { param: 5.1241, kv: 0.123, pleOffloadGB: 4.3754, used: 6.4693, verdict: 'yes', maxContext: 82176 },
      gpu4090: { param: 5.1241, pleOffloadGB: 4.3754, used: 7.8693, verdict: 'yes', maxContext: 131072 },
      // 맥 8비트: 4.7497 + 스케일 1/16 0.2969 + 캐시(창이 있는 모델은 mlx-lm이 8비트로 못 줄인다 → 16비트) 전역 7층 2,048 B × 8,192 + 지역 28층 1,024 B × 2,559 = 0.1777
      //   + 점수 표 0.2656 + 한 층 복사 0.0156 + 8
      apple64: { param: 4.7497, used: 13.5056, verdict: 'yes' },
    },
    E4B: {
      totalParams: 8, pleParams: 2.819, layerCount: 42, kvHeads: 2, globalAttnLayers: 7, slidingPattern: '5:1',
      // 9.6504 + 0.2529 + 배치 칸 512 × 35층 × 2,048 B = 0.0342 + 계산 버퍼 실측선 555 MiB + 8,192칸 × 2,048 B + 64 MiB = 0.6201 + 0.6 = 11.1576
      gpu3060: { param: 9.6504, kv: 0.2529, pleOffloadGB: 5.2508, used: 11.1576, verdict: 'no', maxContext: 0 },
      gpu4090: { param: 9.6504, pleOffloadGB: 5.2508, used: 12.5576, verdict: 'yes', maxContext: 131072 },
      // 7.4506 + 0.4657 + 전역 7층 4,096 B × 8,192 + 지역 35층 2,048 B × 2,559 = 0.3896 + 0.2656 + 0.0313 + 8
      apple64: { param: 7.4506, used: 16.6027, verdict: 'yes' },
    },
  };
  for (const n of ['E2B', 'E4B']) {
    assert.equal(sha256(officialBytes(n)), PINNED[n].sha256);
    const official = officialConfig(n);
    assert.equal(official.model_type, 'gemma4');
    assert.equal(official.text_config.model_type, 'gemma4_text');
    assert.equal(official.text_config.vocab_size_per_layer_input, 262144);
    assert.equal(official.text_config.hidden_size_per_layer_input, 256);
    assert.equal(official.text_config.vocab_size, 262144);
    // 전체 공식 파일: 2.26.0부터 구조 값이 전부 같으면 목록의 그 모델이다(공유 캐시 층까지 아는 행).
    const twin = parseHfConfig(`google/gemma-4-${n}-it`, official, checkpointBytes(n));
    assert.deepEqual([twin.quantAdjustRow, twin.pleParams, twin.pleOffloadVerified], [`Gemma 4 e${n[1]}b`, expected[n].pleParams, true]);
    // 값 하나라도 다르면 기존 미지 구조 키 거부가 글자 하나 다르지 않게 유지된다(래퍼·본체 모두).
    const changed = { ...official, text_config: { ...official.text_config, num_kv_shared_layers: 0 } };
    assert.throws(() => parseHfConfig(`google/gemma-4-${n}-it`, changed, checkpointBytes(n)), (error) => {
      assert.equal(error.message, FULL_OFFICIAL_REJECTION);
      return true;
    });

    const e = expected[n];
    const text = parseHfConfig(`google/gemma-4-${n}-it`, subset(n), checkpointBytes(n));
    const wrapped = parseHfConfig(`google/gemma-4-${n}-it`, { model_type: 'gemma4', text_config: subset(n) }, checkpointBytes(n));
    for (const [shape, m] of [['text', text], ['wrapped', wrapped]]) {
      const label = `${n}/${shape}`;
      matchObject(m, {
        totalParams: e.totalParams, pleParams: e.pleParams, pleOffloadVerified: true, layerCount: e.layerCount,
        kvHeads: e.kvHeads, globalAttnLayers: e.globalAttnLayers, slidingPattern: e.slidingPattern,
        parameterSource: 'uniform-checkpoint', tags: ['dense'],
      }, label);
      const s3060 = simulate(m, gpu3060, 8192, FP16);
      close(s3060.param, e.gpu3060.param, 4, `${label} 3060 param`);
      close(s3060.kv, e.gpu3060.kv, 4, `${label} 3060 kv`);
      close(s3060.pleOffloadGB, e.gpu3060.pleOffloadGB, 4, `${label} 3060 pleOffloadGB`);
      close(s3060.used, e.gpu3060.used, 4, `${label} 3060 used`);
      assert.equal(s3060.verdict, e.gpu3060.verdict, `${label} 3060 verdict`);
      assert.equal(s3060.maxContext, e.gpu3060.maxContext, `${label} 3060 maxContext`);
      assert.deepEqual(s3060.structuralAssumptions, [{ id: PLE_PREMISE_ID, statement: PLE_STATEMENT }], `${label} premise`);
      assert.doesNotMatch(JSON.stringify(s3060), /lazy-or-host|SSD|NVMe/i);
      const s4090 = simulate(m, gpu4090, 8192, FP16);
      close(s4090.param, e.gpu4090.param, 4, `${label} 4090 param`);
      close(s4090.pleOffloadGB, e.gpu4090.pleOffloadGB, 4, `${label} 4090 pleOffloadGB`);
      close(s4090.used, e.gpu4090.used, 4, `${label} 4090 used`);
      assert.equal(s4090.verdict, e.gpu4090.verdict, `${label} 4090 verdict`);
      assert.equal(s4090.maxContext, e.gpu4090.maxContext, `${label} 4090 maxContext`);
      // Apple: 통합 메모리라 PLE 차감·전제 없음(기존 fail-closed 유지)
      const apple = simulate(m, 64, 8192, 8);
      close(apple.param, e.apple64.param, 4, `${label} apple param`);
      assert.equal(apple.pleOffloadGB, 0, `${label} apple pleOffloadGB`);
      close(apple.used, e.apple64.used, 4, `${label} apple used`);
      assert.equal(apple.verdict, e.apple64.verdict, `${label} apple verdict`);
      assert.deepEqual(apple.structuralAssumptions.map((a) => a.id), ['mlx-unquantizable-kv-cache'], `${label} apple premise`);
    }
    // 래퍼에만 PLE 키가 있고 본체에 없으면 본체 기준 — PLE 없음(기존 동작)
    const { vocab_size_per_layer_input, hidden_size_per_layer_input, ...withoutPle } = subset(n);
    const wrapperOnlyPle = parseHfConfig(`google/gemma-4-${n}-it`, {
      model_type: 'gemma4', vocab_size_per_layer_input, hidden_size_per_layer_input, text_config: withoutPle,
    }, checkpointBytes(n));
    assert.equal(wrapperOnlyPle.pleParams, undefined);
    assert.equal(wrapperOnlyPle.pleOffloadVerified, false);
    // 본체가 부풀려졌으면 래퍼가 정직해도 fail-closed
    const hostileWrapped = parseHfConfig(`google/gemma-4-${n}-it`, {
      model_type: 'gemma4', text_config: { ...subset(n), hidden_size_per_layer_input: 512 },
    }, checkpointBytes(n));
    expectFullResidency(hostileWrapped, `${n} hostile wrapped`);
  }
});

test('malformed, mismatched, or non-allowlisted PLE declarations fail closed', () => {
  const honest = subset('E2B');
  const bytes = checkpointBytes('E2B');
  // (a) 타입·범위·오버플로 — pleParams 자체를 만들지 않는다
  const malformed = [
    ['hidden_size_per_layer_input', '256'], ['hidden_size_per_layer_input', 0], ['hidden_size_per_layer_input', -256],
    ['hidden_size_per_layer_input', 1.5], ['hidden_size_per_layer_input', Number.NaN], ['hidden_size_per_layer_input', Number.POSITIVE_INFINITY],
    ['hidden_size_per_layer_input', null], ['hidden_size_per_layer_input', 2 ** 53], ['hidden_size_per_layer_input', 2 ** 40], // 2^40: 곱이 2^53 초과
    ['vocab_size_per_layer_input', '262144'], ['vocab_size_per_layer_input', 0], ['vocab_size_per_layer_input', -1],
    ['vocab_size_per_layer_input', 262144.5], ['vocab_size_per_layer_input', Number.NaN], ['vocab_size_per_layer_input', null],
    ['vocab_size_per_layer_input', 2 ** 53], ['vocab_size_per_layer_input', 2 ** 45],
  ];
  for (const [key, value] of malformed) {
    const m = parseHfConfig('google/gemma-4-E2B-it', { ...honest, [key]: value }, bytes);
    assert.equal(m.pleParams, undefined, `${key}=${String(value)}`);
    expectFullResidency(m, `${key}=${String(value)}`);
  }
  // (b) 양의 안전 정수지만 pinned 검증 치수(262144 × 256)가 아니다 — 선언은 남고 검증만 거부
  const mismatched = [
    ['hidden_size_per_layer_input', 128], ['hidden_size_per_layer_input', 512],
    ['vocab_size_per_layer_input', 262145], ['vocab_size_per_layer_input', 131072],
  ];
  for (const [key, value] of mismatched) {
    const m = parseHfConfig('google/gemma-4-E2B-it', { ...honest, [key]: value }, bytes);
    assert.ok(m.pleParams > 0, `${key}=${value}`);
    expectFullResidency(m, `${key}=${value}`);
  }
  // (c) 허용목록 밖 계열은 정직한 치수라도 기존처럼 검증되지 않는다(PLE_OFFLOAD_FAMILIES 불변)
  for (const modelType of ['gemma4', 'gemma3n_text', 'gemma4_text_v2', 'gemma4-text', 'llama', undefined]) {
    const m = parseHfConfig('example/lookalike', { ...honest, model_type: modelType }, bytes);
    assert.equal(m.pleParams, 2.349, String(modelType));
    expectFullResidency(m, String(modelType));
  }
});

test('PLE verification requires the checkpoint to reconcile with the config body', () => {
  const honest = subset('E2B');
  // (a) 수축된 체크포인트: 4.8e9 B → 2.4B 총량, PLE 2.349B를 빼면 0.05B만 남아 config가 선언한 dense body(~1.64B)를 담을 수 없다.
  //     기준 엔진(2.14.1)은 verified true·GPU param 0.095 GiB였다.
  const deflated = parseHfConfig('google/gemma-4-E2B-it', honest, 4.8e9);
  assert.equal(deflated.totalParams, 2.4);
  assert.equal(deflated.pleParams, 2.349);
  const sim = expectFullResidency(deflated, 'deflated');
  close(sim.param, 4.4703, 4, 'deflated param'); // 2.4e9 × 2 B / 1024³
  // (b) body 추정을 만들 수 없으면(intermediate_size·vocab_size 부재) 정합을 확인할 수 없어 검증하지 않는다
  for (const key of ['intermediate_size', 'vocab_size']) {
    const { [key]: _omitted, ...withoutKey } = honest;
    const m = parseHfConfig('google/gemma-4-E2B-it', withoutKey, checkpointBytes('E2B'));
    assert.equal(m.pleParams, 2.349, key);
    expectFullResidency(m, `without ${key}`);
  }
  // (c) 층 수 부풀리기: 70L이면 PLE 4.698B, 잔여 0.42B < body(70L) — fail-closed
  const inflatedLayers = parseHfConfig('google/gemma-4-E2B-it', {
    ...honest, num_hidden_layers: 70,
    layer_types: [...Array(56).fill('sliding_attention'), ...Array(14).fill('full_attention')],
  }, checkpointBytes('E2B'));
  assert.equal(inflatedLayers.pleParams, 4.698);
  expectFullResidency(inflatedLayers, '70L');
  // (d) 정직한 공식 E4B는 잔여 5.177B ≥ body 4.525B로 통과한다
  assert.equal(parseHfConfig('google/gemma-4-E4B-it', subset('E4B'), checkpointBytes('E4B')).pleOffloadVerified, true);
});

test('RED: layer-count inflation that passes the residual-body floor and cross-profile body mixes fail closed on every calculation surface', () => {
  // 독립 리뷰 P1(2026-09-05): PLE 곱의 세 번째 인자 num_hidden_layers는 pinned 대조에서 빠져 있었다.
  // 공식 E2B 체크포인트에 45층을 선언하면 잔여 하한을 통과하고 verified true → RTX 3060 8GB FP16 48K param 3.8743, verdict yes.
  // 파서의 checkpointSanityParams(paramsFromDims)와 같은 식 — 아래 입력이 "잔여 하한은 통과한다"는 것을 테스트가 스스로 증명한다.
  const denseBodyB = (c, layers) => {
    const q = c.num_attention_heads * c.head_dim;
    const kv = c.num_key_value_heads * c.head_dim;
    const perLayer = 2 * c.hidden_size * q + 2 * c.hidden_size * kv + 3 * c.hidden_size * c.intermediate_size;
    return (layers * perLayer + c.vocab_size * c.hidden_size * (c.tie_word_embeddings ? 1 : 2)) / 1e9;
  };
  const layerTypes = (n, period) => Array.from({ length: n }, (_, i) => (i % period === period - 1 ? 'full_attention' : 'sliding_attention'));
  const pleB = (layers) => (262144 * 256 * layers) / 1e9;
  const passesFloor = (n, c, layers) => PINNED[n].params / 1e9 - pleB(layers) >= denseBodyB(c, layers);
  const expectClosedAt48k = (model, label) => {
    const sim = expectFullResidency(model, label);
    close(sim.param, fullWeightsGB(model), 6, `${label} param`);
    const long = simulate(model, gpu3060, 48000, FP16);
    close(long.param, fullWeightsGB(model), 6, `${label} 48K param`);
    assert.equal(long.pleOffloadGB, 0, `${label} 48K pleOffloadGB`);
    assert.equal(long.verdict, 'no', `${label} 48K verdict`);
    assert.equal(long.maxContext, 0, `${label} 48K maxContext`);
    assert.equal(long.structuralAssumptions, undefined, `${label} 48K premise`);
  };
  // (a) E2B 체크포인트 + 40/45/46층: 하한 통과, 그러나 두 pinned profile 어느 쪽 텐서 형상도 아니다
  for (const [layers, declaredPle] of [[40, 2.684], [45, 3.02], [46, 3.087]]) {
    const cfg = { ...subset('E2B'), num_hidden_layers: layers, layer_types: layerTypes(layers, 5) };
    assert.equal(passesFloor('E2B', cfg, layers), true, `${layers}L passes residual floor`);
    const m = parseHfConfig('google/gemma-4-E2B-it', cfg, checkpointBytes('E2B'));
    assert.equal(m.layerCount, layers);
    assert.equal(m.totalParams, 5.1);
    assert.equal(m.pleParams, declaredPle); // 선언값은 메타데이터로 남는다
    expectClosedAt48k(m, `E2B ${layers}L`);
  }
  // (b) profile 교차·혼합: 각 필드는 어느 공식 profile엔가 있지만 한 profile로 완전히 맞지 않는다 — 전부 하한은 통과하는 입력
  const mixes = [
    ['E2B', { num_hidden_layers: 42, layer_types: layerTypes(42, 6) }, 42], // E2B 본체 + E4B 층 수
    ['E4B', { num_hidden_layers: 35, layer_types: layerTypes(35, 5) }, 35], // E4B 본체 + E2B 층 수
    ['E2B', { intermediate_size: 10240 }, 35], // E2B + E4B intermediate
    ['E4B', { intermediate_size: 6144 }, 42], // E4B + E2B intermediate
    ['E4B', { hidden_size: 1536 }, 42], // E4B + E2B hidden (E2B 본체 필드 둘을 다 넣으면 기존 체크포인트 자릿수 게이트가 먼저 throw한다)
  ];
  for (const [n, patch, layers] of mixes) {
    const cfg = { ...subset(n), ...patch };
    const label = `${n}+${JSON.stringify(patch)}`;
    assert.equal(passesFloor(n, cfg, layers), true, `${label} passes residual floor`);
    const m = parseHfConfig(`google/gemma-4-${n}-it`, cfg, checkpointBytes(n));
    assert.equal(m.pleParams, +pleB(layers).toFixed(3), label);
    expectClosedAt48k(m, label);
  }
  // (c) 완전 profile 일치만 통과한다 — 공식 E2B 35층·1536·6144, E4B 42층·2560·10240
  for (const [n, layers, ple] of [['E2B', 35, 2.349], ['E4B', 42, 2.819]]) {
    const m = parseHfConfig(`google/gemma-4-${n}-it`, subset(n), checkpointBytes(n));
    matchObject(m, { layerCount: layers, pleParams: ple, pleOffloadVerified: true }, n);
  }
});

test('catalog rows and plain GQA are unchanged by the parser guard', () => {
  assert.deepEqual(LOCAL_MODELS.filter((m) => m.pleOffloadVerified === true).map((m) => m.name), ['Gemma 4 e2b', 'Gemma 4 e4b', 'Qwen4-35B-A3B', 'Hy4.1-flash', 'Qwen3.8-Flash-Next']); // 뒤의 셋 = n-gram 표(december-models · llamacpp-own-numbers)
  const rows = {
    'Gemma 4 e2b': { totalParams: 5.1, activeParams: 2.3, pleParams: 2.349, layerCount: 35, kvHeads: 1, hiddenSize: 1536,
      sim: { param: 5.1241, pleOffloadGB: 4.3754, used: 6.3911, verdict: 'yes', maxContext: 131072 } }, // 5.1241 + KV 0.0527(전역 3층 × 폭 512 · 지역 12층) + 배치 칸 0.0059 + 버퍼 실측선 0.6084 + 0.6
    'Gemma 4 e4b': { totalParams: 8, activeParams: 4.5, pleParams: 2.819, layerCount: 42, kvHeads: 2, hiddenSize: 2560,
      sim: { param: 9.6504, pleOffloadGB: 5.2508, used: 11.0345, verdict: 'no', maxContext: 0 } }, // 9.6504 + KV 0.1445(전역 4층 · 지역 20층) + 0.0195 + 버퍼 실측선 0.6201 + 0.6
  };
  for (const [name, { sim: expectedSim, ...fields }] of Object.entries(rows)) {
    const model = LOCAL_MODELS.find((m) => m.name === name);
    matchObject(model, { ...fields, pleOffloadVerified: true, tags: ['dense', 'ple'] }, name);
    const s = simulate(model, gpu3060, 8192, FP16);
    close(s.param, expectedSim.param, 4, `${name} param`);
    close(s.pleOffloadGB, expectedSim.pleOffloadGB, 4, `${name} pleOffloadGB`);
    close(s.used, expectedSim.used, 4, `${name} used`);
    assert.equal(s.verdict, expectedSim.verdict, `${name} verdict`);
    assert.equal(s.maxContext, expectedSim.maxContext, `${name} maxContext`);
    assert.deepEqual(s.structuralAssumptions, [{ id: PLE_PREMISE_ID, statement: PLE_STATEMENT }], `${name} premise`);
    assert.doesNotMatch(JSON.stringify(s), /lazy-or-host|SSD|NVMe/i);
    const apple = simulate(model, 64, 8192, 8);
    assert.deepEqual(apple.structuralAssumptions.map((a) => a.id), ['mlx-unquantizable-kv-cache'], `${name} apple premise`);
    assert.equal(apple.pleOffloadGB, 0, `${name} apple pleOffloadGB`);
  }
  // plain GQA: PLE 키가 없으면 pleParams도 전제도 생기지 않는다
  const plain = parseHfConfig('meta/plain-gqa', {
    model_type: 'llama', torch_dtype: 'bfloat16', num_hidden_layers: 32, num_attention_heads: 32,
    num_key_value_heads: 8, hidden_size: 4096, intermediate_size: 14336, vocab_size: 128256, max_position_embeddings: 131072,
  }, 16e9);
  assert.equal(plain.pleParams, undefined);
  assert.equal(plain.pleOffloadVerified, false);
  assert.equal(simulate(plain, gpu4090, 8192, FP16).structuralAssumptions, undefined);
});

// ── 독립 Astra review(2026-09-06) R1/R2 회귀 — 잔여 body 하한의 입력 검증과 파라미터 출처 ──────────────────
// 두 테스트 모두 리뷰어 재현(RTX 3060 12GB · linux-headless · ctx 8192 · weight/KV 16)을 그대로 고정한다.
const gpu3060x12 = gpu('RTX 3060 12GB', 'linux-headless');
// 다섯 계산 표면의 full residency에 더해 리뷰어 카드(12GB)에서도 전체 가중치·차감 0·전제 없음을 고정하고,
// used/verdict/maxContext가 PLE 메타데이터를 지운 기준 사본과 같음을 요구한다(호출자가 verdict 리터럴을 따로 고정한다).
const expectClosedOn12GB = (model, label) => {
  expectFullResidency(model, label);
  const sim = simulate(model, gpu3060x12, 8192, FP16);
  const reference = simulate({ ...model, pleParams: undefined, pleOffloadVerified: false }, gpu3060x12, 8192, FP16);
  close(sim.param, fullWeightsGB(model), 6, `${label} 12GB param`);
  assert.equal(sim.pleOffloadGB, 0, `${label} 12GB pleOffloadGB`);
  assert.equal(sim.structuralAssumptions, undefined, `${label} 12GB premise`);
  assert.equal(sim.used, reference.used, `${label} 12GB used`);
  assert.equal(sim.verdict, reference.verdict, `${label} 12GB verdict`);
  assert.equal(sim.maxContext, reference.maxContext, `${label} 12GB maxContext`);
  return sim;
};

test('RED: malformed vocab_size cannot lower the PLE residual-body floor', () => {
  // 리뷰어 재현 R1: 수축된 E4B 체크포인트(13.6e9 B → 6.8B)는 정상 vocab_size에서 잔여 3.98B < body 4.525B로 닫히지만,
  // vocab_size=-1은 truthy라 임베딩 항(−0.67B)이 body를 낮춰 verified true → 12GB param 7.4152·verdict yes·ctx 40450.
  // 바꾸는 키는 vocab_size 하나뿐이다. 두 입력 모두 6.8e9 × 2 B / 1024³ = 12.6660 GiB 전체 상주여야 한다.
  const deflatedBytes = 13_600_000_000;
  for (const [v, label] of [[262144, 'deflated honest'], [-1, 'deflated vocab_size=-1']]) {
    const m = parseHfConfig('google/gemma-4-E4B-it', { ...subset('E4B'), vocab_size: v }, deflatedBytes);
    matchObject(m, { totalParams: 6.8, pleParams: 2.819, parameterSource: 'uniform-checkpoint' }, label);
    const sim = expectClosedOn12GB(m, label);
    close(sim.param, 12.666, 3, `${label} 12GB param`);
    assert.equal(sim.verdict, 'no', `${label} 12GB verdict`);
    assert.equal(sim.maxContext, 0, `${label} 12GB maxContext`);
  }
  // 공식 E4B 체크포인트(7,996,156,490 × 2 B)에서도 vocab_size가 양의 안전 정수가 아니면 PLE 인증만 닫힌다 —
  // 문자열·소수는 산술 강제변환으로, 음수는 임베딩 항 삭제로 종래 verified true였다(12GB param 9.6504·verdict tight).
  // 0·null은 body 추정 불가로 이미 닫혀 있던 값이다. 전부 8e9 × 2 B / 1024³ = 14.9012 GiB 전체 상주.
  for (const v of [-1, '262144', 1.5, 0, null]) {
    const label = `E4B vocab_size=${JSON.stringify(v)}`;
    const m = parseHfConfig('google/gemma-4-E4B-it', { ...subset('E4B'), vocab_size: v }, checkpointBytes('E4B'));
    matchObject(m, { totalParams: 8, pleParams: 2.819, parameterSource: 'uniform-checkpoint' }, label);
    const sim = expectClosedOn12GB(m, label);
    close(sim.param, 14.9012, 4, `${label} 12GB param`);
    assert.equal(sim.verdict, 'no', `${label} 12GB verdict`);
    assert.equal(sim.maxContext, 0, `${label} 12GB maxContext`);
  }
  // E2B 공식 체크포인트 + 문자열 vocab_size: 종래 verified true(8GB param 5.1241·verdict yes·pleOffloadGB 4.3754)
  // → 9.4995 GiB 전체 상주(8GB에서 no). 12GB에서는 전체 상주 5.1B FP16도 11.04 GiB로 들어간다(2.24.0은 tight) — 차감 0이 요점.
  const e2bString = parseHfConfig('google/gemma-4-E2B-it', { ...subset('E2B'), vocab_size: '262144' }, checkpointBytes('E2B'));
  matchObject(e2bString, { totalParams: 5.1, pleParams: 2.349 }, 'E2B vocab_size="262144"');
  const e2bSim = expectClosedOn12GB(e2bString, 'E2B vocab_size="262144"');
  close(e2bSim.param, 9.4995, 4, 'E2B string 12GB param');
  assert.equal(e2bSim.verdict, 'yes', 'E2B string 12GB verdict');
  assert.equal(simulate(e2bString, gpu3060, 8192, FP16).verdict, 'no', 'E2B string 8GB verdict');
  // 비안전 정수(±2^53)는 임베딩 항이 자릿수째 무너져 기존 체크포인트 자릿수 게이트가 먼저 거부한다(throw) — 수치 fit 없음.
  // E2B의 -1·1.5도 같은 게이트(잔여 body ~1.2B vs 5.1B)에 걸린다. 이 거부는 유지되어야 하며 verified true로 열리면 안 된다.
  for (const [n, v] of [['E4B', 2 ** 53], ['E4B', -(2 ** 53)], ['E2B', 2 ** 53], ['E2B', -1], ['E2B', 1.5]]) {
    assert.throws(
      () => parseHfConfig(`google/gemma-4-${n}-it`, { ...subset(n), vocab_size: v }, checkpointBytes(n)),
      /자릿수가 달라요/, `${n} vocab_size=${v}`
    );
  }
  // positive control: 공식 subset + 공식 체크포인트는 그대로 인증된다
  for (const n of ['E2B', 'E4B']) {
    assert.equal(parseHfConfig(`google/gemma-4-${n}-it`, subset(n), checkpointBytes(n)).pleOffloadVerified, true, n);
  }
});

test('RED: model-name parameter estimates cannot certify PLE offload', () => {
  // 리뷰어 재현 R2: checkpoint bytes도 safetensors 증거도 없는 E4B subset에 이름 단서만 주면 totalParams 7.4(model-name)가
  // 잔여 하한을 통과해 verified true → 12GB param 8.5328·verdict yes·ctx 19832. 실제 체크포인트 크기를 모르는 상태를
  // checkpoint-reconciled 차감으로 표시한 것이다. 이름 추정 자체(일반 추정)는 남기되 PLE 인증은 닫는다.
  const expectedFull = { 'example/7.4B': [7.4, 13.7836], 'example/8B': [8, 14.9012] }; // totalParams · ×1e9×2 B/1024³
  for (const [id, [totalParams, fullGiB]] of Object.entries(expectedFull)) {
    for (const totalSize of [null, undefined]) {
      for (const evidence of [undefined, null]) {
        const label = `${id} totalSize=${String(totalSize)} evidence=${String(evidence)}`;
        const m = parseHfConfig(id, subset('E4B'), totalSize, evidence);
        matchObject(m, { totalParams, pleParams: 2.819, parameterSource: 'model-name' }, label);
        const sim = expectClosedOn12GB(m, label);
        close(sim.param, fullGiB, 4, `${label} 12GB param`);
        assert.equal(sim.verdict, 'no', `${label} 12GB verdict`);
        assert.equal(sim.maxContext, 0, `${label} 12GB maxContext`);
      }
    }
  }
  // 정수가 아닌 checkpoint bytes는 uniform-checkpoint 추정은 남지만 PLE 인증 출처로는 쓰지 않는다
  const fractional = parseHfConfig('google/gemma-4-E4B-it', subset('E4B'), checkpointBytes('E4B') + 0.5);
  matchObject(fractional, { totalParams: 8, pleParams: 2.819, parameterSource: 'uniform-checkpoint' }, 'fractional totalSize');
  assert.equal(expectClosedOn12GB(fractional, 'fractional totalSize').verdict, 'no', 'fractional totalSize 12GB verdict');
  // positive controls: 실제 출처가 있으면 기존대로 인증된다 — 공식 checkpoint bytes / safetensors 증거 / 둘 다
  const evidence = {
    revision: 'ee0ef6023621cff504d758262d4e04895a5af4a2',
    safetensorsParameters: { BF16: PINNED.E4B.params }, safetensorsTotal: PINNED.E4B.params,
  };
  const controls = [
    ['checkpoint bytes', parseHfConfig('google/gemma-4-E4B-it', subset('E4B'), checkpointBytes('E4B')), 'uniform-checkpoint'],
    ['safetensors evidence', parseHfConfig('google/gemma-4-E4B-it', subset('E4B'), null, evidence), 'hf-safetensors-parameters'],
    ['evidence + bytes', parseHfConfig('google/gemma-4-E4B-it', subset('E4B'), checkpointBytes('E4B') + 1_000_000, evidence), 'hf-safetensors-parameters'],
  ];
  for (const [label, m, parameterSource] of controls) {
    matchObject(m, { totalParams: 8, pleParams: 2.819, parameterSource, pleOffloadVerified: true }, label);
    const sim = simulate(m, gpu3060x12, 8192, FP16);
    close(sim.param, 9.6504, 4, `${label} 12GB param`);
    close(sim.pleOffloadGB, 5.2508, 4, `${label} 12GB pleOffloadGB`);
    assert.deepEqual(sim.structuralAssumptions, [{ id: PLE_PREMISE_ID, statement: PLE_STATEMENT }], `${label} premise`);
  }
});

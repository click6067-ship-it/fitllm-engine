// 그래픽카드 한 장 — 공개 실측이 회귀 기준이다 (2.25.0 보정).
// 2.24.0까지는 가중치 12% + KV 15% + 토큰당 31.5 KiB를 런타임 몫으로 얹었다. GGUF 파일 크기는 블록 스케일을 이미 담고 있고,
// llama.cpp가 실제로 더 잡는 것은 계산 버퍼(한 장·기본 배치에서 0.25–0.8 GiB)라서 27B–31B 모델이 24GB 카드에서 "안 맞음"으로 나왔다.
// 네 가지를 고정한다.
// ① 총량: 디스플레이가 꺼진 카드에서 잰 전체 VRAM보다 계산이 작지 않고, 실제로 돈 구성을 "안 맞음"이라고 하지 않는다.
// ② 반대쪽: 실제로 메모리 부족이 난 구성은 계속 "안 맞음"이고, 전문가 층을 RAM에 두고 돌린 구성을 "넉넉"이라고 하지 않는다.
// ③ 손계산: 계산 버퍼·슬라이딩 캐시·양자화 캐시의 크기는 llama.cpp 소스의 식 그대로다.
// ④ 범위: 여러 장·GB10·맥은 이 보정의 대상이 아니다(비교할 실측이 없거나 방향이 다르다).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcKVCache, calcMaxContext, calcRuntimeOverhead, combineGpus, gpuDevice, parseHfConfig, simulate, simulateStack, slidingSplit, suggestFixGpu,
} from '../engine.js';

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;
const card = (name, env = 'linux-headless') => gpuDevice(GPUS.find((g) => g.name === name), env);
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const bpwOf = (tier) => GPU_QUANTS.find((q) => q.tier === tier).bpw;
const near = (actual, expected, tol, label) => assert.ok(Math.abs(actual - expected) <= tol, `${label}: ${actual} vs ${expected}`);
const measured = JSON.parse(readFileSync(new URL('../fixtures/measured.json', import.meta.url), 'utf8'))
  .filter((m) => m.device === 'RTX 4090' && m.measurementKind === 'system_total_peak');
const open = JSON.parse(readFileSync(new URL('./fixtures/local-llm-advisor-runs-2026-12-30.json', import.meta.url), 'utf8'));

test('원장: RTX 4090 전체 VRAM 실측 — 단위·범위·출처가 적혀 있다', () => {
  assert.ok(measured.length >= 9, `${measured.length} rows`);
  for (const m of measured) {
    assert.equal(m.unit, 'GiB', m.caseId);
    assert.equal(m.includesOsReserve, true, m.caseId);
    assert.ok(m.caseId && m.modelRevision && m.scope && m.reporter, m.caseId);
  }
});

test('총량: 카드에서 잰 VRAM보다 작게 계산하지 않고, 돈 구성을 "안 맞음"이라고 하지 않는다', () => {
  for (const m of measured) {
    const s = simulate(byName(m.model), card(m.device), m.ctx, { weightBpw: bpwOf(m.quant), kvBits: m.kvBits });
    assert.ok(s.used >= m.measuredPeakGB, `${m.caseId}: ${s.used.toFixed(2)} < measured ${m.measuredPeakGB}`);
    assert.notEqual(s.verdict, 'no', `${m.caseId}: ran at ${m.measuredPeakGB} GiB but we say ${s.used.toFixed(2)} of ${s.memoryGB}`);
  }
});

test('다른 사람이 잰 값 하나: Qwen4-35B-A3B Q4_K_M 32K는 RTX 4090에서 21.1 GiB — 그 파일로 세면 그보다 작지 않고 0.5 GiB 안이다', () => {
  // https://computingforgeeks.com/run-qwen4-35b-a3b-locally/ (2026-12 · 빌린 Ubuntu 24.04 · llama.cpp b13815 · ggml-org의 파일). 카드 전체인지 최댓값인지 적혀 있지 않아 원장에는 넣지 않는다
  const m = byName('Qwen4-35B-A3B');
  const { smallest } = m.ggufFiles.Q4_K_M;
  assert.equal(smallest[0], 'ggml-org/Qwen4-35B-A3B-GGUF');
  const { used } = simulate({ ...m, ggufFiles: { Q4_K_M: { counted: smallest } } }, card('RTX 4090'), 32768, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 });
  assert.ok(used >= 21.1 && used <= 21.6, used.toFixed(2));
});

test('메모리 부족: Gemma 4 31B Q4_K_M · 64K · 16비트 캐시는 RTX 4090에서 계속 "안 맞음"', () => {
  // cudaMalloc이 1,200 MiB KV 버퍼를 못 잡고 실패했다. 같은 64K를 8비트 캐시로는 돌렸다(위 원장 행).
  const s = simulate(byName('Gemma 4 31b'), card('RTX 4090'), 65536, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 });
  assert.equal(s.verdict, 'no', s.used.toFixed(2));
});

test('공개 실행 기록: 카드에 다 올려 돌린 220건 가운데 "안 맞음"이라고 하는 것은 하나도 없다', () => {
  // 2.24.0은 19건, 2.25.0은 4건(Qwen 3.8 27B Q6_K — 가장 큰 공개 파일로 세던 때)을 틀렸다. 2.26.0부터 가장 많이 받는 파일로 센다.
  const full = open.rows.filter((r) => r[5] === 'full');
  assert.equal(full.length, 220);
  const wrong = full.filter(([gpu, model, quant, ctx]) => simulate(byName(model), card(gpu), ctx, { weightBpw: bpwOf(quant), kvBits: 16 }).verdict === 'no');
  assert.deepEqual(wrong, []);
});

test('공개 실행 기록: 전문가 층을 RAM에 둔 51건을 "넉넉"이라고 하지 않고, 12GB 카드의 gpt-oss-20b(4K) 말고는 4K 이상 문맥이 전부 "안 맞음"이다', () => {
  const ram = open.rows.filter((r) => r[5] === 'experts-in-ram');
  assert.equal(ram.length, 51);
  for (const [gpu, model, quant, ctx] of ram) {
    const s = simulate(byName(model), card(gpu), ctx, { weightBpw: bpwOf(quant), kvBits: 16 });
    // 원본에는 같은 구성을 카드에 다 올려 실패한 기록이 없다 — "다 올리면 안 들어간다"의 증거가 아니라 배포자의 선택이다. 특히 12GB 카드의
    // gpt-oss-20b 6건은 다 올려도 들어간다: 공식 파일로 문맥 4,608에 11.89 / 12 "빠듯"이고, 실제 로그(#15789)의 합도 10,949 + 398 + CUDA 약 394 = 11,741 MiB다.
    assert.notEqual(s.verdict, 'yes', `${gpu} ${model} ${quant} ${ctx}: ${s.used.toFixed(2)} of ${s.memoryGB}`);
    if (model === 'gpt-oss-20b' && s.memoryGB === 12 && ctx <= 4608) assert.equal(s.verdict, 'tight', `${gpu} ${ctx}: ${s.used.toFixed(2)}`);
    else if (ctx > 512) assert.equal(s.verdict, 'no', `${gpu} ${model} ${quant} ${ctx}: ${s.used.toFixed(2)} of ${s.memoryGB}`);
  }
});

test('손계산: 런타임 몫 = 계산 버퍼 (어휘 + 폭 × 2) × 512 × 4 B + 64 MiB, 어텐션 마스크 1 KiB/토큰, 가중치 몫은 0', () => {
  // 버퍼에서 가장 큰 것은 배치 512개의 출력 점수(어휘 × 512 × F32)와 그 입력·정규화 결과(폭 × 512 × F32 두 장)다.
  // 마스크 = 문맥 × ubatch 512 × F16 2 B = 1,024 B/토큰(llama-graph.cpp build_attn_inp_kq_mask, flash attention 켬)
  const q = { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 };
  const MiB = 1024 ** 2;
  for (const [name, vocab, hidden] of [['Qwen 3.6 27B', 248320, 5120], ['Llama-3.1-8B-Instruct', 128256, 4096], ['Gemma 4 31b', 262144, 5376], ['Muse-Glimmer-1.5-30B', 202048, 6656]]) {
    for (const ctx of [8192, 131072]) {
      const ov = calcRuntimeOverhead(byName(name), ctx, q, card('RTX 4090'));
      assert.equal(ov.paramOverheadGB, 0);
      near(ov.activationOverheadGB, ((vocab + 2 * hidden) * 2048 + 64 * MiB + ctx * 1024) / GiB, 1e-9, `${name} ctx ${ctx}`);
    }
  }
  // 전 층이 문맥만큼 잡는 모델 + 16비트 캐시 = KV에 덧붙는 몫이 없다
  assert.equal(calcRuntimeOverhead(byName('Qwen 3.6 27B'), 32768, q, card('RTX 4090')).kvOverheadGB, 0);
});

// 한 장 · 전 층 GPU · flash attention 켬 · ubatch 512로 뜬 공개 로그의 "CUDA0 compute buffer size" (github.com/ggml-org/llama.cpp/issues/N)
//   [이슈, 모델, 어휘, 폭, 문맥, MiB]. 23546은 전문가 가중치만 RAM, 22786은 43층 중 40층이 GPU다.
// 버퍼 하나의 크기만 견준다 — 그 구성이 카드에 들어갔다는 증거가 아니다. 12건은 그래픽카드, 3건은 통합 메모리 보드다:
//   18466 = GB10, 15969 = Jetson Thor(문맥 131K 실행 중 다른 오류로 멈춤), 23094 = Jetson Orin 64GB(초안 모델용 버퍼 800.02 MiB를 더 잡은 뒤 메모리 부족).
const COMPUTE_BUFFER_LOGS = [
  [8935, 'Llama 3.1 8B', 128256, 4096, 16128, 258.5], [13727, 'Llama 3.1 8B', 128256, 4096, 1024, 258.5],
  [9949, 'Llama 3.1 8B', 128256, 4096, 131072, 416.0], [18466, 'Llama 3.1 8B', 128256, 4096, 132096, 419.01],
  [10664, 'Llama 3.2 1B', 128256, 2048, 8192, 254.5], [20866, 'Qwen3 32B', 151936, 5120, 32768, 306.75],
  [15390, 'gpt-oss-20b', 201088, 2880, 2048, 398.38], [15789, 'gpt-oss-20b', 201088, 2880, 32768, 398.38],
  [12758, 'Gemma 3 12B', 262144, 3840, 21000, 519.5], [14097, 'Gemma 3 27B', 262144, 5376, 32768, 522.5],
  [15969, 'Gemma 3 4B', 262208, 2560, 131072, 517.12], [22786, 'Gemma 4 E4B', 262144, 2560, 131072, 538.0],
  [23577, 'Qwen3.6-27B', 248320, 5120, 148224, 505.0], [23546, 'Qwen3.6-35B-A3B', 248320, 2048, 131072, 511.0],
  [23094, 'Qwen3.6-35B-A3B', 248320, 2048, 262144, 804.02],
];
test('계산 버퍼: 공개 로그 15건(카드 12 · GB10과 Jetson 3)의 버퍼 크기보다 작지 않고, 0.25 GiB 넘게 크지도 않다', () => {
  for (const [issue, name, vocabSize, hiddenSize, ctx, logged] of COMPUTE_BUFFER_LOGS) {
    const shape = { name, totalParams: 8, layerCount: 32, kvHeads: 8, kvHeadDim: 128, vocabSize, hiddenSize, maxContext: 262144 };
    const mib = calcRuntimeOverhead(shape, ctx, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 }, card('RTX 4090')).activationOverheadGB * 1024;
    assert.ok(mib >= logged, `#${issue} ${name} ${ctx}: ${mib.toFixed(1)} < logged ${logged}`);
    assert.ok(mib - logged <= 256, `#${issue} ${name} ${ctx}: ${mib.toFixed(1)} vs logged ${logged}`);
  }
});

test('계산 버퍼: 카탈로그 모델은 전부 어휘·폭을 알고, 모르는 구조는 로그의 최댓값 0.8 GiB로 센다', () => {
  const q = { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 };
  for (const m of LOCAL_MODELS) {
    const base = calcRuntimeOverhead(m, 512, q, card('RTX 4090')).activationOverheadGB - 512 * 1024 / GiB; // 마스크를 뺀 계산 버퍼
    const measured = ((m.promptBuffer?.minMiB || 0) + 64) / 1024; // 실측 바닥이 있는 행(Inkling 792 MiB)은 그 값까지
    assert.ok(base > 0.2 && base <= Math.max(0.65, measured), `${m.name}: ${base}`); // 0.8이면 어휘나 폭을 못 찾은 것이다
  }
  const unknown = { name: 'unknown', totalParams: 8, layerCount: 32, kvHeads: 8, kvHeadDim: 128, maxContext: 131072 };
  near(calcRuntimeOverhead(unknown, 512, q, card('RTX 4090')).activationOverheadGB, 0.8 + 512 * 1024 / GiB, 1e-9, 'unknown shape');
});

test('작은 모델: 8GB 카드의 Llama 3.1 8B Q4_K_M 2K는 "넉넉" — 큰 모델의 버퍼를 물리지 않는다', () => {
  // 4.56 + KV 0.25 + 버퍼 0.32 + 마스크 0.002 + Windows 2.0 = 7.13. 어휘가 두 배인 모델의 버퍼(0.8)를 물리면 7.61로 "빠듯"이 된다.
  const s = simulate(byName('Llama-3.1-8B-Instruct'), card('RTX 4060 Ti 8GB', 'windows-display'), 2048, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 });
  assert.equal(s.verdict, 'yes', s.used.toFixed(2));
});

test('손계산: 슬라이딩 캐시는 창 + 512칸(256 단위 올림)을 잡는다 — Gemma 4 31B 1,200 MiB', () => {
  // llama-kv-cache-iswa.cpp: size_swa = GGML_PAD(min(size_base, n_swa × 1 + n_ubatch), 256) = 1,024 + 512 = 1,536칸
  // 로컬 50층 × 2(K,V) × 16헤드 × 256 × 2 B × 1,536 = 1,258,291,200 B = 1,200 MiB — 메모리 부족 메시지의 크기와 같다
  const m = byName('Gemma 4 31b');
  const { localLayers } = slidingSplit(m);
  const local = 2 * m.kvHeads * m.kvHeadDim * 2 * localLayers;
  assert.equal(local * 1536, 1200 * 1024 ** 2);
  const ov = calcRuntimeOverhead(m, 32768, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 }, card('RTX 4090'));
  near(ov.kvOverheadGB, local * 512 / GiB, 1e-9, 'extra cells'); // calcKVCache는 창 1,024칸(구조 값)까지만 센다
  // 문맥이 그보다 짧으면 문맥만큼(256칸 단위 올림)만 잡는다: 1,200토큰 → 1,280칸, 512토큰 → 512칸
  const kv = (ctx) => { const q = { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 }; return simulate(m, card('RTX 4090'), ctx, q).kv + calcRuntimeOverhead(m, ctx, q, card('RTX 4090')).kvOverheadGB; };
  const global = 2 * m.globalKvHeads * m.globalHeadDim * 2 * slidingSplit(m).globalLayers;
  for (const [ctx, cells] of [[1200, 1280], [512, 512], [513, 768], [1, 256]]) near(kv(ctx), (local + global) * cells / GiB, 1e-9, `${ctx} tokens`);
});

test('손계산: 창이 256의 배수가 아니면 올림한다 — Flint 513 + 512 = 1,025 → 1,280칸', () => {
  const m = byName('Flint');
  const { localLayers } = slidingSplit(m);
  const local = 2 * m.kvHeads * m.kvHeadDim * 2 * localLayers;
  const ov = calcRuntimeOverhead(m, 32768, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 }, card('RTX 4090'));
  near(ov.kvOverheadGB, local * (1280 - 513) / GiB, 1e-9, 'padded cells');
});

test('손계산: 8비트·4비트 캐시는 블록 스케일까지 센다 — Q8_0 34/32 B, Q4_0 18/32 B', () => {
  const m = byName('Qwen 3.6 27B');
  for (const [kvBits, scale] of [[8, 34 / 32], [4, 18 / 16]]) {
    const ov = calcRuntimeOverhead(m, 65536, { weightBpw: bpwOf('Q4_K_M'), kvBits }, card('RTX 4090'));
    near(ov.kvOverheadGB, calcKVCache(m, 65536, kvBits).totalGB * (scale - 1), 1e-9, `${kvBits}-bit`);
  }
});

test('손계산: 문맥은 256칸 단위로 올려 잡는다 — Gemma 4 31B Q5_K_M · 18,945토큰은 24GB 카드를 넘는다', () => {
  // llama-context.cpp: cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256) → 18,944(74묶음) 다음은 19,200칸. 창(1,024)보다 긴 문맥에서는 풀어텐션 10층만 늘어 칸마다 81,920 B다
  const q = { weightBpw: bpwOf('Q5_K_M'), kvBits: 16 };
  const at = (ctx) => simulate(byName('Gemma 4 31b'), card('RTX 4090'), ctx, q);
  assert.equal(at(18944).verdict, 'tight', at(18944).used.toFixed(3));
  assert.equal(at(18945).verdict, 'no', at(18945).used.toFixed(3));
  near(at(18945).used - at(18944).used, 256 * (10 * 2 * 8 * 256 * 2 + 1024) / GiB, 1e-9, 'one more block of 256 cells');
  assert.equal(at(18945).used, at(19200).used);
  // 마스크도 같은 칸 수를 쓴다
  const ov = (ctx) => calcRuntimeOverhead(byName('Qwen 3.6 27B'), ctx, q, card('RTX 4090')).activationOverheadGB;
  assert.equal(ov(8193), ov(8448));
  assert.ok(ov(8193) > ov(8192));
});

test('압축할 수 없는 캐시: 헤드 폭이 32의 배수가 아니면 llama.cpp가 8·4비트 캐시로는 시작하지 않는다 — 16비트로 세고 그렇게 밝힌다', () => {
  // OpenLLaMA 3B v2 공식 config: 3,200 / 32 = 100 (https://huggingface.co/openlm-research/open_llama_3b_v2/raw/main/config.json)
  const m = parseHfConfig('openlm-research/open_llama_3b_v2', {
    model_type: 'llama', hidden_size: 3200, intermediate_size: 8640, num_hidden_layers: 26, num_attention_heads: 32, num_key_value_heads: 32,
    max_position_embeddings: 2048, vocab_size: 32000, torch_dtype: 'float16', tie_word_embeddings: false,
  }, 6853038080);
  assert.equal(m.kvHeadDim, 100);
  const id = 'llamacpp-unquantizable-kv-cache';
  const r3090 = GPUS.find((g) => g.name === 'RTX 3090');
  for (const d of [card('RTX 3060 8GB'), combineGpus([r3090, r3090]), gpuDevice(GPUS.find((g) => g.name === 'DGX Spark 128GB'))]) {
    const f16 = simulate(m, d, 2048, { weightBpw: 16, kvBits: 16 });
    assert.equal((f16.structuralAssumptions || []).find((a) => a.id === id), undefined);
    for (const kvBits of [8, 4]) {
      const s = simulate(m, d, 2048, { weightBpw: 16, kvBits });
      assert.equal(s.used, f16.used, `${d.gpu.name} ${kvBits}-bit`);
      assert.equal(s.kv, f16.kv);
      assert.equal(s.verdict, f16.verdict);
      assert.equal(s.maxContext, f16.maxContext);
      assert.deepEqual([s.kvBits, s.quant.kvBits], [16, 16], '센 정밀도를 돌려준다 — 화면·링크가 만들 수 없는 캐시를 말하지 않는다');
      const p = s.structuralAssumptions.find((a) => a.id === id);
      for (const phrase of ['32', '16-bit', 'refuses to start']) assert.ok(p.statement.includes(phrase), phrase);
      const stack = simulateStack([{ model: m, ctx: 2048, weightBpw: 16, kvBits }], d);
      assert.equal(stack.used, f16.used);
      assert.equal(stack.parts[0].kvBits, 16);
      assert.ok(stack.structuralAssumptions.some((a) => a.id === id));
    }
  }
  // 안 되는 캐시로 낮추라고 권하지 않는다
  const small = { type: 'gpu', gpu: { name: 'test 7GB' }, env: 'linux-headless', memoryGB: 7, reserveGB: 0.6, headroomRatio: 0.05, _os: 0, gpuCount: 1 };
  assert.equal(simulate(m, small, 2048, { weightBpw: 16, kvBits: 16 }).verdict, 'no');
  assert.notEqual(suggestFixGpu(m, small, 2048, { weightBpw: 16, kvBits: 16 })?.kind, 'kv');
  // 이 카드에서 "넉넉"이라고 답하던 조합이다
  assert.notEqual(simulate(m, card('RTX 3060 8GB'), 2048, { weightBpw: 16, kvBits: 8 }).verdict, 'yes');
  // 맥은 이 경로가 아니고, 카탈로그 모델의 헤드 폭은 전부 32의 배수다
  assert.equal((simulate(m, appleDevice(32), 2048, 8).structuralAssumptions || []).find((a) => a.id === id), undefined);
  for (const x of LOCAL_MODELS) assert.equal((simulate(x, card('RTX 4090'), 4096, { weightBpw: 4, kvBits: 8 }).structuralAssumptions || []).find((a) => a.id === id), undefined, x.name);
});

test('512토큰보다 짧은 문맥은 배치도 그만큼 짧다 — 배치는 요청한 토큰 수로 줄고, 칸은 그 뒤에 256 단위로 올린다', () => {
  // llama-context.cpp: n_batch = min(n_ctx, n_batch), n_ubatch = min(n_batch, n_ubatch), 그다음 n_ctx = GGML_PAD(n_ctx, 256).
  // Qwen 3.6 27B: 어휘 248,320 · 폭 5,120 · 캐시 토큰당 64 KiB
  // 더 큰 공개 파일의 몫을 여유로 남기는 규칙은 public-files.test.mjs가 본다 — 여기서는 센 파일 하나만 둔다
  const row = byName('Qwen 3.6 27B');
  const m = { ...row, ggufFiles: { Q6_K: { counted: row.ggufFiles.Q6_K.counted } } };
  const q = { weightBpw: bpwOf('Q6_K'), kvBits: 16 };
  const ov = (ctx) => calcRuntimeOverhead(m, ctx, q, card('RTX 4090')).activationOverheadGB * GiB;
  const bytes = (batch, cells) => (248320 + 2 * 5120) * batch * 4 + 64 * MiB + cells * batch * 2;
  for (const [ctx, batch, cells] of [[100, 100, 256], [256, 256, 256], [257, 257, 512], [511, 511, 512], [512, 512, 512], [513, 512, 768]]) {
    assert.equal(ov(ctx), bytes(batch, cells), `${ctx} tokens`);
  }
  // 판정과 최대 문맥도 같은 셈을 쓴다: 512칸 캐시(32 MiB)와 고정분을 뺀 자리를 토큰 하나 몫((어휘 + 2 × 폭) × 4 B + 마스크 512칸 × 2 B)으로 나눈다
  const d = { ...card('RTX 4090', 'linux-display'), memoryGB: 21.83 }; // 답이 257과 512 사이에 오도록 고른 크기
  const s = simulate(m, d, 8192, q);
  const room = (d.memoryGB - d.reserveGB - s.param - s.linearState) * GiB - 32 * MiB - 64 * MiB;
  const most = Math.floor(room / ((248320 + 2 * 5120) * 4 + 512 * 2));
  assert.ok(most > 257 && most < 512, String(most));
  assert.equal(simulate(m, d, most, q).verdict, 'tight');
  assert.equal(simulate(m, d, most + 1, q).verdict, 'no');
  assert.equal(calcMaxContext(m, { ...d, headroomRatio: 0 }, q), most);
});

test('손계산: DeepSeek의 고정 작업 공간·FP32 상태에는 캐시 블록 스케일을 곱하지 않는다', () => {
  const m = byName('DeepSeek-V4-Flash');
  const ck = m.compressedKv;
  const q = { weightBpw: bpwOf('Q4_K_M'), kvBits: 4 };
  const perToken = ck.caches.reduce((s, x) => s + (x.layers * x.dim) / x.ratio, 0);
  const elements = perToken * 65536 + ck.windowSize * ck.headDim * ck.windowLayers;
  assert.ok(ck.workspaceBytes === 512 * 1024 ** 2 && ck.stateBytes > 0);
  near(calcRuntimeOverhead(m, 65536, q, card('RTX 4090')).kvOverheadGB, elements * (18 / 32 - 0.5) / GiB, 1e-9, 'quantized tensors only');
});

test('정밀도 값: 0·음수·숫자 아님은 어떤 장비에서도 "안 맞음"이다', () => {
  const m = byName('Llama-3.1-8B-Instruct');
  const r3090 = GPUS.find((g) => g.name === 'RTX 3090');
  for (const d of [card('RTX 3060 8GB', 'windows-display'), combineGpus([r3090, r3090]), gpuDevice(GPUS.find((g) => g.name === 'DGX Spark 128GB')), appleDevice(128)]) {
    for (const bad of [0, -8, NaN, Infinity, 'q8', '', true, [8], {}]) {
      for (const q of [{ weightBpw: 4, kvBits: bad }, { weightBpw: bad, kvBits: 16 }]) {
        const s = simulate(m, d, 131072, q);
        assert.equal(s.verdict, 'no', `${JSON.stringify(q)} ${bad}`);
        assert.equal(s.maxContext, 0, `${JSON.stringify(q)} ${bad}`);
        assert.equal(calcMaxContext(m, d, q), 0);
        assert.equal(simulateStack([{ model: m, ctx: 131072, ...q }], d).verdict, 'no');
        assert.equal((s.structuralAssumptions || []).find((a) => a.id === 'llamacpp-unquantizable-kv-cache'), undefined);
      }
    }
  }
  // 숫자로 읽히는 문자열은 그 숫자로 계산한다 — 문자열이면 공개 파일 크기 하한(정확히 같은 bpw만 찾는다)을 놓쳐 적게 세던 길이다
  const text = { weightBpw: String(bpwOf('Q4_K_M')), kvBits: '8' };
  assert.equal(simulate(byName('Qwen 3.6 27B'), card('RTX 4090'), 8192, text).used, simulate(byName('Qwen 3.6 27B'), card('RTX 4090'), 8192, { weightBpw: bpwOf('Q4_K_M'), kvBits: 8 }).used);
  // kvBits를 아예 안 주면 종래대로 16비트다
  assert.equal(simulate(m, card('RTX 4090'), 8192, { weightBpw: 4 }).used, simulate(m, card('RTX 4090'), 8192, { weightBpw: 4, kvBits: 16 }).used);
});

test('최대 문맥: 한 장짜리 카드 전부에서 판정과 같은 식을 쓴다 — 최대 문맥은 "넉넉", 그 위는 아니다', () => {
  let checked = 0;
  for (const g of GPUS.filter((x) => !x.unifiedMemory && !x.count)) {
    for (const m of LOCAL_MODELS) {
      for (const [tier, kvBits] of [['Q4_K_M', 16], ['Q4_K_M', 8], ['Q8_0', 4]]) {
        const q = { weightBpw: bpwOf(tier), kvBits };
        const d = gpuDevice(g);
        const max = calcMaxContext(m, d, q);
        if (max < 1) { assert.notEqual(simulate(m, d, 1, q).verdict, 'yes', `${m.name} ${g.name}`); continue; }
        assert.equal(simulate(m, d, max, q).verdict, 'yes', `${m.name} @ ${g.name} ${tier}/${kvBits} max ${max}`);
        if (max < m.maxContext) {
          assert.ok(max < 512 || max % 256 === 0, `${m.name} @ ${g.name}: ${max}`); // 256칸 단위로 잡히므로 최대 문맥도 그 단위다(배치가 줄어드는 512토큰 미만은 예외)
          assert.notEqual(simulate(m, d, max + 1, q).verdict, 'yes', `${m.name} @ ${g.name} ${tier}/${kvBits} max+1`);
        }
        checked++;
      }
    }
  }
  assert.ok(checked > 2500, `${checked} checked`); // 빈 반복으로 통과하지 않게 — 2.25.0에서 2,712조합
});

test('전제: 대화마다 따로 잡는 메모리가 큰 모델의 한 장 판정은 대화 슬롯 하나 기준이라고 밝힌다', () => {
  // 네 슬롯(llama-server·LM Studio 기본)이면 창 3개를 더 잡는다: Gemma 4 31B 3 × 1,024칸 × 819,200 B = 2.34 GiB.
  // 하이브리드는 순환 상태를 3개 더 잡는다: Qwen 3.6 27B 3 × 0.1443 GiB = 0.43 GiB(4슬롯 할당 로그 = llama.cpp #19345).
  const q = { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 };
  const premise = (name, device) => (simulate(byName(name), device, 8192, q).structuralAssumptions || []).find((a) => a.id === 'llamacpp-one-chat-slot');
  for (const name of ['Gemma 4 31b', 'Qwen 3.6 27B', 'Qwen 3.8 27B']) {
    const p = premise(name, card('RTX 4090'));
    assert.ok(p, name);
    for (const phrase of ['one chat slot', 'Ollama', 'llama-server', 'LM Studio', 'four', '2.3 GiB', '0.4 GiB', '-np 1']) assert.ok(p.statement.includes(phrase), phrase);
  }
  // 네 슬롯이어도 0.25 GiB가 안 되는 모델(창 128인 gpt-oss, 소형 Gemma, 상태가 작은 Qwen 35B)과 대화별 고정분이 없는 모델에는 붙이지 않는다
  for (const name of ['gpt-oss-20b', 'Gemma 4 e2b', 'Gemma 4 e4b', 'Llama-3.1-8B-Instruct']) assert.equal(premise(name, card('RTX 4090')), undefined, name);
  // 이 셈을 쓰지 않는 경로에는 붙이지 않는다
  const r3090 = GPUS.find((g) => g.name === 'RTX 3090');
  for (const d of [combineGpus([r3090, r3090]), gpuDevice(GPUS.find((g) => g.name === 'DGX Spark 128GB')), appleDevice(64)]) assert.equal(premise('Gemma 4 31b', d), undefined);
});

test('범위: 여러 장·GB10 묶음은 2.24.0의 런타임 몫 그대로다(맥은 mac-prompt-memory.test.mjs)', () => {
  const m = byName('Gemma 4 31b');
  const q = { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 };
  const two = GPUS.find((g) => g.name === 'RTX 3090');
  for (const [label, device, units] of [
    ['2× RTX 3090', combineGpus([two, two]), 1],
    ['preset ×N', gpuDevice(GPUS.find((g) => g.count > 1 && !g.unifiedMemory)), 1],
    ['2× DGX Spark', gpuDevice(GPUS.find((g) => g.name === '2× DGX Spark 128GB')), 2],
  ]) {
    const s = simulate(m, device, 32768, q);
    const ov = calcRuntimeOverhead(m, 32768, q, device);
    near(ov.paramOverheadGB, s.param * 0.12, 1e-9, label);
    near(ov.kvOverheadGB, s.kv * 0.15, 1e-9, label);
    near(ov.activationOverheadGB, 32768 * 0.00003 * units, 1e-9, label);
  }
  // GB10 한 대: 가중치 몫 0, 나머지는 2.21.4 그대로(test/gb10-measured.test.mjs)
  const spark = gpuDevice(GPUS.find((g) => g.name === 'DGX Spark 128GB'));
  const ov = calcRuntimeOverhead(m, 32768, q, spark);
  near(ov.kvOverheadGB, simulate(m, spark, 32768, q).kv * 0.15, 1e-9, 'GB10');
  near(ov.activationOverheadGB, 32768 * 0.00003, 1e-9, 'GB10');
});

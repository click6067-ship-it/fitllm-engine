// 정답지 = llama.cpp 자신의 계산. 카탈로그 모델마다 공개 GGUF 하나의 머리글만 받아(가중치 없음) 공식 빌드 b13845의 llama-fit-params로
// 문맥 8K–1M에서 카드에 잡는 가중치·캐시·계산 버퍼를 뽑았다(파일과 리비전은 픽스처에 있다).
// 2.25.0까지 버퍼 공식은 공개 로그 15건(문맥 256K까지, 보통 구조)에 맞춘 것이라, 희소 어텐션 모델의 긴 문맥에서 최대 4.1 GiB 모자랐다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { GPUS, GPU_QUANTS, LOCAL_MODELS, calcKVCache, calcRuntimeOverhead, expertLayers, gpuDevice, simulate, simulateOffload, structuralAssumptions } from '../engine.js';

const GiB = 1024 ** 3;
const KEY = JSON.parse(readFileSync(new URL('./fixtures/llamacpp-memory-2026-12-31.json', import.meta.url), 'utf8'));
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const card = (name) => gpuDevice(GPUS.find((g) => g.name === name));
const Q4 = { weightBpw: GPU_QUANTS.find((q) => q.tier === 'Q4_K_M').bpw, kvBits: 16 };
const D = card('RTX 4090');
// 우리 답의 캐시와 버퍼(MiB)
const ours = (m, ctx) => {
  const s = simulate(m, D, ctx, Q4);
  const o = calcRuntimeOverhead(m, ctx, Q4, D);
  return { cache: (s.kv + s.linearState + o.kvOverheadGB) * 1024, buffer: o.activationOverheadGB * 1024 };
};
const whole = KEY.rows.filter((r) => r[2] === 0);
// llama.cpp에 준 바로 그 파일을 센 것 — 이름으로 물으면 다른 배포자의 파일일 수 있다. 층별 크기는 같은 파일의 머리글에서 읽은 것이다
const HEADERS = JSON.parse(readFileSync(new URL('./fixtures/gguf-expert-layers-2026-12-31.json', import.meta.url), 'utf8')).files;
const splitOf = (m, f) => {
  const all = f.layerBytes.flatMap(([bytes, n]) => Array(n).fill(bytes));
  const layers = all.slice(0, expertLayers(m).layers.length); // 끝에 붙은 초안용(MTP) 층은 켜지 않으면 올라가지 않는다
  return [f.fileBytes - f.tableBytes - f.tokenEmbeddingBytes - all.reduce((sum, b) => sum + b, 0), f.largestTensor, f.tokenEmbeddingBytes, layers.flatMap((bytes) => [bytes, 1])];
};
const sameFile = (name) => {
  const f = KEY.files[name];
  const layers = HEADERS.find((h) => h.repo === f.repo && h.fileBytes === f.bytes);
  return {
    ...byName(name),
    ggufFiles: { Q4_K_M: { counted: [f.repo, f.bytes, f.separateOutput ? f.inputTable[0] : 0, f.lookupTableBytes || 0] } },
    ggufRamSplit: layers && { Q4_K_M: { counted: splitOf(byName(name), layers) } },
  };
};

test('정답지는 카탈로그 전체다 — 빠진 것은 이 빌드가 읽지 못하는 DeepSeek-V4.1뿐', () => {
  const missing = LOCAL_MODELS.map((m) => m.name).filter((n) => !KEY.files[n]);
  assert.deepEqual(missing, ['DeepSeek-V4.1-Flash-1017', 'DeepSeek-V4.1-Flash-1214']);
  for (const n of Object.keys(KEY.files)) assert.ok(byName(n), n);
  assert.ok(whole.length >= 200, `${whole.length} rows`);
  for (const f of Object.values(KEY.files)) assert.match(f.revision, /^[0-9a-f]{40}$/);
});

test('캐시: 모든 모델이 llama.cpp와 6 MiB 안에서 같다', () => {
  for (const [name, ctx, , , cache] of whole) {
    const m = byName(name);
    const workspace = (m.compressedKv?.workspaceBytes || 0) / 1024 ** 2; // DeepSeek-V4 계열은 추론 엔진이 더 잡는 작업 공간을 함께 센다
    const got = ours(m, ctx).cache;
    assert.ok(got >= cache - 6, `${name} ${ctx}: ${got.toFixed(1)} < llama.cpp ${cache}`);
    assert.ok(got <= cache + 6 + workspace, `${name} ${ctx}: ${got.toFixed(1)} vs llama.cpp ${cache}`);
  }
});

test('계산 버퍼: 어느 문맥에서도 llama.cpp보다 작지 않고, 넉넉해도 0.35 GiB까지다', () => {
  for (const [name, ctx, , , , buffer] of whole) {
    const got = ours(byName(name), ctx).buffer;
    assert.ok(got >= buffer, `${name} ${ctx}: ${got.toFixed(1)} < llama.cpp ${buffer} MiB`);
    assert.ok(got <= buffer + 360, `${name} ${ctx}: ${got.toFixed(1)} vs llama.cpp ${buffer} MiB`);
  }
});

test('실측 직선은 필요한 행에만 있다 — 없애면 그 행은 llama.cpp보다 작아진다', () => {
  for (const m of LOCAL_MODELS.filter((x) => x.promptBuffer)) {
    const { promptBuffer, ...plain } = m;
    const short = whole.filter(([name, ctx, , , , buffer]) => name === m.name && ours(plain, ctx).buffer < buffer);
    assert.ok(short.length > 0, `${m.name}: promptBuffer not needed`);
  }
});

test('손계산: 희소 어텐션의 색인 키 — GLM-5.2·5.3은 78층 가운데 21층에만 있다', () => {
  // 토큰당 (512 + 64) × 78층 × 2 B + 색인 키 128 × 21층 × 2 B = 89,856 + 5,376 = 95,232 B
  for (const name of ['GLM-5.2', 'GLM-5.3']) assert.equal(calcKVCache(byName(name), 1, 16).kvPerToken, 89856 + 5376);
  // GLM-5.4는 가운데 28층을 두 번 돌고, 두 번째 바퀴는 창 128 + 512 → 256 단위로 올린 768칸만 둔다: 28 × 576 × 2 B × 768 = 23.625 MiB
  const extra = ours(byName('GLM-5.4'), 131072).cache - ours(byName('GLM-5.3'), 131072).cache;
  assert.ok(Math.abs(extra - (28 * 576 * 2 * 768) / 1024 ** 2) < 1e-6, String(extra));
});

test('전문가를 모두 RAM에 두면: 카드에 남는 것이 llama.cpp보다 작지 않고, 옮긴 전문가도 RAM에 다 센다', () => {
  const rows = KEY.rows.filter((r) => r[2] > 1);
  assert.ok(rows.length >= 16);
  for (const [name, ctx, , weights, cache, buffer, ram] of rows) {
    const m = sameFile(name);
    const n = expertLayers(m).layers.length;
    const s = simulateOffload(m, D, ctx, Q4, { layers: n });
    const got = s.cardUsedGB - D.reserveGB;
    const llama = (weights + cache + buffer) / 1024;
    assert.ok(got >= llama, `${name} ${ctx}: ${got.toFixed(2)} < llama.cpp ${llama.toFixed(2)} GiB`);
    // 넉넉한 까닭: 복사하는 전문가 텐서가 늘 둘 떠 있다고 본다
    assert.ok(got <= llama + 2.25, `${name} ${ctx}: ${got.toFixed(2)} vs llama.cpp ${llama.toFixed(2)} GiB`);
    // 초안용(MTP) 층의 작은 텐서와 토크나이저가 든 머리글은 빼지 않아 그만큼 넉넉하다(GLM-5.2 · 5.3: 0.3 GiB)
    const over = s.cardWeightsGB * 1024 - weights;
    assert.ok(over >= -1 && over <= 330, `${name}: card weights ${over.toFixed(0)} MiB above llama.cpp's ${weights}`);
    // RAM = 전문가 + 토큰 임베딩 + 표(파일에서 읽는 것도 llama.cpp는 이 칸에 적는다)
    const inRam = (s.ramWeightsGB + (s.tableOnDiskGB || 0)) * 1024;
    assert.ok(Math.abs(inRam - ram) <= 2, `${name}: RAM ${inRam.toFixed(0)} vs ${ram} MiB`);
  }
});

test('작은 카드: GLM-5.3-Flash는 16 GB, Qwen3.8-Flash-Next는 8 GB 카드 + RAM으로 돌아간다', () => {
  const big = simulateOffload(byName('GLM-5.3-Flash'), card('RTX 4060 Ti 16GB'), 8192, Q4, { systemRamGB: 192 });
  assert.equal(big.verdict, 'yes', JSON.stringify(big));
  assert.equal(simulateOffload(byName('GLM-5.3-Flash'), card('RTX 4060 Ti 16GB'), 8192, Q4, { systemRamGB: 128 }).reason, 'ram');
  const small = simulateOffload(byName('Qwen3.8-Flash-Next'), card('RTX 4060'), 8192, Q4, { systemRamGB: 96 });
  assert.equal(small.verdict, 'yes', JSON.stringify(small));
});

test('4 GiB가 넘는 입력층 표는 RAM이 아니라 파일에서 읽는다 — 크기를 따로 알려 준다', () => {
  // https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/llama-model-loader.cpp#L1213
  const s = simulateOffload(byName('Qwen4-35B-A3B'), card('RTX 4060'), 8192, Q4);
  const table = simulate(byName('Qwen4-35B-A3B'), card('RTX 4060'), 8192, Q4).pleOffloadGB;
  assert.ok(table > 10);
  assert.equal(s.tableOnDiskGB, table);
  const m = byName('Qwen4-35B-A3B');
  const [, , embedding, runs] = m.ggufRamSplit.Q4_K_M.counted;
  const layers = runs.flatMap((bytes, i) => (i % 2 ? [] : Array(runs[i + 1]).fill(bytes)));
  const moved = layers.slice(0, s.layers).reduce((sum, bytes) => sum + bytes, embedding);
  assert.ok(Math.abs(s.ramWeightsGB - moved / GiB) < 1e-9, 'RAM = 옮긴 전문가와 토큰 임베딩만');
  assert.equal(simulateOffload(byName('gpt-oss-120b'), D, 8192, Q4).tableOnDiskGB, undefined);
  // 사용자에게 하는 말도 같다: 파일에서 읽으니 빠른 SSD에 두라
  assert.ok(structuralAssumptions(m, D, 16, Q4.weightBpw, 8192).some((a) => /read from the GGUF file/.test(a.statement)));
});

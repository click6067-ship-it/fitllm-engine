// 입력 단어표(token_embd)는 카드에 올라가지 않는다. 2.25.0까지는 카드에 있다고 셌다 — Qwen3.8-27B에서 0.6 GiB(Q4) ~ 2.4 GiB(16비트) 높았다.
// llama.cpp는 입력층을 언제나 CPU에 둔다("there is very little benefit to offloading the input layer, so always keep it on the CPU"):
//   https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model.cpp (dev_input)
// 출력층이 따로 없는(묶인) 모델은 같은 표를 출력층으로 카드에 한 번 더 올리므로 빼지 않는다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcParamMemory, combineGpus, gpuDevice, parseHfConfig, simulate, simulateOffload, structuralAssumptions,
} from '../engine.js';

const MiB = 1024 ** 2;
const GiB = 1024 ** 3;
const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
const KEY = read('./fixtures/llamacpp-memory-2026-12-31.json');
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const card = (name, env) => gpuDevice(GPUS.find((g) => g.name === name), env);
const D = card('RTX 4090');
const q = (tier, kvBits = 16) => ({ weightBpw: GPU_QUANTS.find((x) => x.tier === tier).bpw, kvBits });
const weights = (m, tier, device = D) => simulate(m, device, 8192, q(tier)).param * GiB;
const near = (a, b, tol, label) => assert.ok(Math.abs(a - b) <= tol, `${label ?? ''} ${a} vs ${b}`);
const whole = KEY.rows.filter((r) => r[2] === 0);
const unread = (m) => ({ ...m, ggufFiles: undefined }); // 파일을 모르는 모델 — 표의 크기를 어휘 × 폭으로 센다
const withFile = (m, file) => ({ ...m, ggufFiles: { Q4_K_M: { counted: file } } }); // 잰 그 파일 [저장소, 바이트, 입력 단어표, 낱말 표]

test('규칙: 공개 파일 50개 모두, llama.cpp가 카드에 올리는 가중치 = 텐서 전체 − 입력 단어표(출력층이 따로 있을 때) − 낱말 표', () => {
  for (const [name, f] of Object.entries(KEY.files)) {
    const loaded = whole.find((r) => r[0] === name)[3];
    const rest = (f.tensorBytes - (f.separateOutput ? f.inputTable[0] : 0) - (f.lookupTableBytes || 0)) / MiB;
    // 초안(MTP) 층이 든 파일은 그 층만큼 덜 올라가기도 한다 — 켜면 올라가고, Hy3처럼 늘 올라가는 모델도 있어 우리는 빼지 않는다
    assert.ok(loaded <= rest + 1 && loaded >= rest - (f.draftBytes || 0) / MiB - 1, `${name}: llama.cpp ${loaded} vs ${rest.toFixed(0)}`);
  }
});

test('손계산: Qwen3.8-27B — 파일을 모르면 248,320낱말 × 5,120폭을 그 단계의 가장 작은 형식으로 뺀다', () => {
  const m = unread(byName('Qwen 3.8 27B'));
  const table = 248320 * 5120;
  // 5비트 단계의 가장 작은 형식은 4.5비트(Q4_K) — unsloth의 Qwen3.8-27B UD-Q5_K_M이 그렇게 둔다
  for (const [tier, bits] of [['Q4_K_M', 4.25], ['Q5_K_M', 4.5], ['Q6_K', 6.5625], ['Q8_0', 8.5], ['FP16', 16]]) {
    const all = weights(m, tier, combineGpus([GPUS.find((g) => g.name === 'RTX 4090'), GPUS.find((g) => g.name === 'RTX 4090')])); // 여러 장은 종래대로 전부 센다
    near(all - weights(m, tier), (table * bits) / 8, 1, tier);
    assert.ok(Math.abs(simulate(m, D, 8192, q(tier)).inputTableGB - (table * bits) / 8 / GiB) < 1e-9, tier);
  }
});

test('이름으로 물으면 센 파일의 머리글에서 읽은 크기를 뺀다 — 공식 config가 묶여 있어도 파일에 출력층이 따로 있으면', () => {
  for (const m of LOCAL_MODELS) {
    for (const [tier, { counted }] of Object.entries(m.ggufFiles || {})) near(simulate(m, D, 8192, q(tier)).inputTableGB * GiB, counted[2] || 0, 1, `${m.name} ${tier}`);
  }
  // XHToken의 공식 Q4_K_M: token_embd BF16 131,072 × 2,560 = 671,088,640 B, output.weight 따로
  near(simulate(byName('Spark-X2.6-4B'), D, 8192, q('Q4_K_M')).inputTableGB * GiB, 131072 * 2560 * 2, 1);
});

test('묶인 출력층 · 맥 · DGX Spark · 여러 장에서는 빼지 않는다', () => {
  for (const name of ['Gemma 4 31b', 'Gemma 4 12b', 'Llama-3.2-3B-Instruct', 'Spark-X2.5-4B', 'Qwen3-0.6B']) assert.equal(simulate(byName(name), D, 8192, q('Q4_K_M')).inputTableGB, 0, name);
  const m = byName('Qwen 3.8 27B');
  const pair = combineGpus([GPUS.find((g) => g.name === 'RTX 4090'), GPUS.find((g) => g.name === 'RTX 4090')]);
  for (const device of [appleDevice(64), card('DGX Spark 128GB'), pair]) assert.equal(simulate(m, device, 8192, q('Q4_K_M')).inputTableGB, 0, device.name);
});

test('출력층이 따로 있다고 적은 행은 공개 파일에도 output.weight가 있다', () => {
  const deducted = Object.keys(KEY.files).filter((name) => simulate(unread(byName(name)), D, 8192, q('Q4_K_M')).inputTableGB > 0);
  for (const name of deducted) assert.equal(KEY.files[name].separateOutput, true, name);
  // 파일에는 있는데 빼지 않는 행 = 공식 config가 묶여 있다고 하는 둘(공식 GGUF에는 output.weight가 없다)
  assert.deepEqual(Object.keys(KEY.files).filter((name) => KEY.files[name].separateOutput && !deducted.includes(name)), ['Qwen3-0.6B', 'Qwen3-1.7B']);
});

test('같은 파일이면 llama.cpp보다 작게 세지 않는다 — 가중치 + 캐시 + 버퍼, 모델 50개 · 문맥 8K–1M', () => {
  for (const [name, ctx, , w, cache, buffer] of whole) {
    const f = KEY.files[name];
    const s = simulate(withFile(byName(name), [f.repo, f.bytes, f.separateOutput ? f.inputTable[0] : 0, f.lookupTableBytes || 0]), D, ctx, q('Q4_K_M'));
    const got = (s.used - s.reserve) * 1024;
    assert.ok(got >= w + cache + buffer, `${name} ${ctx}: ${got.toFixed(0)} < llama.cpp ${w + cache + buffer} MiB`);
  }
});

test('실측 12건: 잰 그 파일로 계산하면 카드 전체 사용량보다 작지 않고, 1 GiB 넘게 높지 않다', () => {
  const runs = read('../fixtures/measured.json').filter((r) => r.reporter === 'Kingy.ai');
  assert.equal(runs.length, 12);
  for (const r of runs) {
    const bytes = Number(/([\d,]+) B/.exec(r.modelRevision)[1].replace(/,/g, ''));
    const model = { ...byName(r.model), builds: { kind: 'gguf', files: { Q4_K_M: { bytes, names: [] } } } };
    const s = simulate(model, card('RTX 4090', 'linux-headless'), r.ctx, q('Q4_K_M', r.kvBits));
    const over = s.used - r.measuredMiB / 1024;
    assert.ok(over >= 0 && over < 1, `${r.caseId}: ${over.toFixed(2)} GiB over`);
  }
});

test('붙여넣은 파일: 단계 이름이 4비트 이상일 때만 빼고, vLLM용 저장소(safetensors)에서는 빼지 않는다', () => {
  const m = byName('Qwen 3.8 27B');
  const file = (kind, tier, bytes) => ({ ...m, builds: { kind, files: { [tier]: { bytes, names: [] } } } });
  const own = (tier, bytes) => (bytes * 8) / (m.totalParams * 1e9); // 표준 단계가 아닌 파일은 파일 자신의 비트로 부른다
  const cut = (model, bpw) => simulate(model, D, 8192, { weightBpw: bpw, kvBits: 16 }).inputTableGB * GiB;
  const table = 248320 * 5120;
  near(cut(file('gguf', 'Q4_K_M', 17106775008), q('Q4_K_M').weightBpw), (table * 4.25) / 8, 1);
  near(cut(file('gguf', 'UD-Q4_K_XL', 17900000000), own('UD-Q4_K_XL', 17900000000)), (table * 4.25) / 8, 1);
  near(cut(file('gguf', 'Q5_K_S', 19000000000), own('Q5_K_S', 19000000000)), (table * 4.5) / 8, 1);
  assert.equal(cut(file('gguf', 'IQ3_XXS', 11000000000), own('IQ3_XXS', 11000000000)), 0);
  assert.equal(cut(file('gguf', 'MXFP4', 15000000000), own('MXFP4', 15000000000)), 0);
  assert.equal(cut(file('safetensors', 'FP8', 29000000000), own('FP8', 29000000000)), 0);
});

test('붙여넣은 저장소의 config: tie_word_embeddings가 분명히 false일 때만 뺀다', () => {
  const config = { model_type: 'llama', architectures: ['LlamaForCausalLM'], num_hidden_layers: 32, hidden_size: 4096, intermediate_size: 14336, num_attention_heads: 32, num_key_value_heads: 8, vocab_size: 128256, max_position_embeddings: 131072, torch_dtype: 'bfloat16' };
  const table = (extra) => simulate(parseHfConfig('someone/Some-8B', { ...config, ...extra }, 16060522496), D, 8192, q('Q4_K_M')).inputTableGB * GiB;
  near(table({ tie_word_embeddings: false }), (128256 * 4096 * 4.25) / 8, 1);
  assert.equal(table({ tie_word_embeddings: true }), 0);
  assert.equal(table({}), 0); // 기본값이 계열마다 다르다 — 모르면 카드에 있다고 센다
});

test('카드 + RAM: 전문가를 하나도 옮기지 않은 배치는 카드만의 답과 같다', () => {
  const m = byName('Qwen 3.6 35B-A3B');
  const alone = simulate(m, D, 8192, q('Q4_K_M'));
  near(simulateOffload(m, D, 8192, q('Q4_K_M'), { layers: 0 }).cardUsedGB, alone.used, 1e-9);
});

test('사용자에게도 말한다 — 빠진 크기와, 표를 카드에 올리는 프로그램에서는 그만큼 더 든다는 것', () => {
  const m = byName('Qwen 3.8 27B');
  const said = structuralAssumptions(m, D, 16, q('Q4_K_M').weightBpw, 8192).find((a) => a.id === 'llamacpp-input-table-in-ram');
  assert.match(said.statement, /system RAM/);
  // 묶인 모델에는 없고, 표가 0.5 GiB보다 작으면(Llama 3.1 8B Q4 0.26) 적지 않는다 — 모든 답에 붙는 소음이 된다
  for (const [name, tier, shown] of [['Gemma 4 31b', 'Q4_K_M', false], ['Llama-3.1-8B-Instruct', 'Q4_K_M', false], ['Llama-3.1-8B-Instruct', 'FP16', true]]) {
    assert.equal(structuralAssumptions(byName(name), D, 16, q(tier).weightBpw, 8192).some((x) => x.id === 'llamacpp-input-table-in-ram'), shown, `${name} ${tier}`);
  }
  near(calcParamMemory(m, q('Q4_K_M').weightBpw, D).totalGB, simulate(m, D, 8192, q('Q4_K_M')).param, 1e-9);
});

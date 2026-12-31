// 카드 메모리가 모자랄 때 — 전문가(MoE) 층의 일부를 컴퓨터 메모리(RAM)에 두고 돌리는 실행(llama.cpp --n-cpu-moe).
// 2.25.0까지는 "안 맞음"에서 끝났다. 8–16 GB 카드에서 35B급 MoE를 이렇게 돌리는 것이 지금 가장 흔한 사용법이라, 그 답은 반쪽이었다.
// 정답지는 우리 공식이 아니다.
//  ① 공개 GGUF 머리글: 층마다 전문가 텐서가 실제로 몇 바이트인가
//  ② llama.cpp 자신의 배치 계산(llama-fit-params) 72건
//  ③ 실제 카드에서 전문가를 RAM에 두고 끝까지 돈 공개 실행 51건, llama.cpp 저자의 gpt-oss 안내
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, combineGpus, expertLayers, expertsFromConfig, gpuDevice, modelFromHfRepo, simulate, simulateOffload,
} from '../engine.js';

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;
const read = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const headers = read('gguf-expert-layers-2026-12-31.json').files;
const splits = read('llamacpp-expert-splits-2026-12-31.json');
const configs = read('moe-configs-2026-12-31.json').configs;
const runs = read('local-llm-advisor-runs-2026-12-30.json').rows.filter((r) => r[5] === 'experts-in-ram');
const card = (name, env = 'linux-headless') => gpuDevice(GPUS.find((g) => g.name === name), env);
const byId = (id) => LOCAL_MODELS.find((m) => m.aliases?.includes(id));
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const bpwOf = (tier) => GPU_QUANTS.find((q) => q.tier === tier).bpw;
const spread = (rle) => rle.flatMap(([bytes, n]) => Array(n).fill(bytes));
// 이 파일을 그 모델의 공식 구조에 붙인 것 — 붙여넣은 링크가 만드는 모델과 같다
const Q4 = bpwOf('Q4_K_M');
const withFile = (id, bytes, table, tier = 'Q4_K_M') => ({ ...byId(id), builds: { kind: 'gguf', baseId: id, files: { [tier]: { bytes, ...(table ? { tableBytes: table } : {}) } } } });

test('구조: 전문가 층의 위치와 크기가 공개 GGUF 머리글과 같다', () => {
  assert.ok(headers.length >= 40, `${headers.length} files`);
  for (const f of headers) {
    const row = byId(f.model);
    const x = expertLayers(row);
    assert.ok(x, `${row.name} has no expert layers`);
    const inFile = f.listed ? f.layers : Array.from({ length: f.layers[1] - f.layers[0] + 1 }, (_, i) => f.layers[0] + i);
    // GGUF에는 초안용(MTP) 층이 맨 뒤에 하나 더 붙기도 한다 — 본체의 층만 견준다
    assert.deepEqual(x.layers, inFile.slice(0, x.layers.length), `${row.name} · ${f.repo} ${f.tier}`);
    assert.ok(inFile.length - x.layers.length <= 1, `${row.name}: ${inFile.length} layers in the file, ${x.layers.length} here`);
    // 끝자리까지 같다. gpt-oss는 전문가마다 바이어스 셋, Gemma 4는 전문가마다 배율 하나가 더 있다
    const extra = row.name.startsWith('gpt-oss') ? 3 * row.experts.count * row.experts.width : row.name.startsWith('Gemma 4') ? row.experts.count : 0;
    for (const p of f.expertParams) assert.equal(p, x.paramsPerLayer + extra, `${row.name} · ${f.repo}`);
  }
});

test('구조: 공식 config에서 읽은 전문가 층이 카탈로그 행과 같다', () => {
  let checked = 0;
  for (const [id, { revision, ...c }] of Object.entries(configs)) {
    const row = byId(id);
    const config = c.mlp_layer_types ? { ...c, mlp_layer_types: [...c.mlp_layer_types].map((t) => (t === 'd' ? 'dense' : 'sparse')) } : c;
    const read = expertsFromConfig(config);
    if (!row.experts) { assert.equal(read, undefined, id); continue; }
    if (row.experts.at) { assert.equal(read, undefined, id); continue; } // Nemotron은 config에 어느 층이 전문가 층인지 적혀 있지 않다
    assert.deepEqual(expertLayers({ ...row, experts: read }), expertLayers(row), id);
    checked++;
  }
  assert.ok(checked >= 21, `${checked} configs`);
});

test('구조: 처음 보는 계열이나 뜻을 모르는 배치는 읽지 않는다', () => {
  const c = { ...configs['Qwen/Qwen3.6-35B-A3B'] };
  assert.ok(expertsFromConfig(c));
  for (const change of [{ model_type: 'brand_new_moe' }, { decoder_sparse_step: 2 }, { moe_layer_freq: 2 }, { num_experts: 0 }, { num_experts_per_tok: '8' }, { moe_intermediate_size: undefined }]) {
    assert.equal(expertsFromConfig({ ...c, ...change }), undefined, JSON.stringify(change));
  }
});

test('붙여넣은 파일: 어떤 공개 파일에서 몇 층을 옮겨도, 카드에 남는 가중치와 RAM으로 간 전문가를 실제보다 작게 세지 않는다', () => {
  for (const f of headers) {
    const tier = f.tier === 'F16' ? 'FP16' : 'Q4_K_M'; // 이름이 아니라 크기로 센다 — F16 파일만 나머지 텐서가 16비트다
    const model = withFile(f.model, f.fileBytes, f.tableBytes, tier);
    const n = expertLayers(model).layers.length;
    const real = spread(f.layerBytes);
    // 파일 끝에 초안용(MTP) 층이 붙어 있어도 켜지 않으면 카드에 올라가지 않는다(llamacpp-own-numbers.test.mjs의 GLM-5.2·GLM-5.3-Flash).
    // 그 층의 전문가는 여기서 빼고, 카드에 올라가지 않는 나머지(그 층의 작은 텐서, 토크나이저가 든 머리글)는 64 MiB까지 봐준다
    const draft = real.splice(n).reduce((sum, b) => sum + b, 0);
    // 토큰 임베딩은 늘 RAM에 있다(출력층이 같은 텐서를 쓰는 Gemma만 카드에도 올린다)
    const file = f.fileBytes - f.tableBytes - draft - (f.model.startsWith('google/gemma') ? 0 : f.tokenEmbeddingBytes);
    let moved = 0;
    for (let k = 1; k <= n; k++) {
      moved += real[k - 1];
      const stays = file - moved;
      const s = simulateOffload(model, card('RTX 4090'), 8192, { weightBpw: bpwOf(tier), kvBits: 16 }, { layers: k });
      assert.ok(s.cardWeightsGB * GiB + 64 * MiB >= stays, `${f.repo} ${f.tier}, ${k}/${n}: ${(s.cardWeightsGB).toFixed(2)} < real ${(stays / GiB).toFixed(2)} GiB`);
      assert.ok(s.ramWeightsGB * GiB >= moved, `${f.repo} ${f.tier}, ${k}/${n}: RAM ${s.ramWeightsGB.toFixed(2)} < real ${(moved / GiB).toFixed(2)} GiB`);
      // 다 옮기면 여유로 얹는 층이 없다 — 늘 RAM에 있는 토큰 임베딩까지 세야 상한이다(lmstudio-community의 Gemma 4 26B: 14.16이라 답했는데 14.66)
      if (k === n) assert.ok(s.ramWeightsGB * GiB >= moved + f.tokenEmbeddingBytes, `${f.repo} ${f.tier}: RAM ${s.ramWeightsGB.toFixed(2)} < experts + embedding ${((moved + f.tokenEmbeddingBytes) / GiB).toFixed(2)}`);
      // 넉넉해도 한 층 + 전문가가 아닌 몫의 정밀도 차이까지다
      const slack = draft + f.tokenEmbeddingBytes + Math.max(...real) + moved / k + (f.elements - expertLayers(model).paramsPerLayer * n) * (9.5 / 8);
      assert.ok(s.cardWeightsGB * GiB <= stays + slack, `${f.repo} ${f.tier}, ${k}/${n}: too cautious by ${((s.cardWeightsGB * GiB - stays) / GiB).toFixed(2)} GiB`);
    }
  }
});

test('목록 모델: 권하는 배치(--n-cpu-moe)가 읽어 본 공개 파일 전부에서 카드에 들어가고, RAM도 옮긴 전문가보다 작게 세지 않는다', () => {
  // 층마다 크기가 다르다: bartowski의 Nex-N2.5-Pro는 앞쪽 층이 커서 앞 15층이 평균 18층만큼이고, unsloth의 Qwen4는 앞 32층이 평균 30.6층만큼이다
  let checked = 0;
  for (const f of headers) {
    const row = byId(f.model);
    if (!row.ggufRamSplit?.[f.tier] || row.nativeFp4Params) continue; // 출시 4비트를 더 큰 정밀도로 다시 만든 파일(DeepSeek-V4-Pro)은 세는 대상이 아니다
    const n = expertLayers(row).layers.length;
    const real = spread(f.layerBytes);
    const draft = real.splice(n).reduce((sum, b) => sum + b, 0);
    const file = f.fileBytes - f.tableBytes - draft - (f.model.startsWith('google/gemma') ? 0 : f.tokenEmbeddingBytes);
    for (let k = 1, moved = 0; k <= n; k++) {
      moved += real[k - 1];
      const s = simulateOffload(row, card('RTX 4090'), 8192, { weightBpw: bpwOf(f.tier), kvBits: 16 }, { layers: k });
      assert.ok(s.cardWeightsGB * GiB + 64 * MiB >= file - moved, `${f.repo} ${f.tier}, ${k}/${n}: card ${s.cardWeightsGB.toFixed(2)} < real ${((file - moved) / GiB).toFixed(2)} GiB`);
      assert.ok(s.ramWeightsGB * GiB + 64 * MiB >= moved, `${f.repo} ${f.tier}, ${k}/${n}: RAM ${s.ramWeightsGB.toFixed(2)} < real ${(moved / GiB).toFixed(2)} GiB`);
      if (k === n) assert.ok(s.ramWeightsGB * GiB >= moved + f.tokenEmbeddingBytes, `${f.repo} ${f.tier}: RAM ${s.ramWeightsGB.toFixed(2)} < experts + embedding`);
      checked++;
    }
  }
  assert.ok(checked >= 1500, String(checked));
});

test('카드 전체: llama.cpp가 스스로 계산한 72개 배치보다 작게 답하지 않는다', () => {
  assert.equal(splits.splits.length, 72);
  for (const [id, ctx, cpuMoe, onCard, inRam] of splits.splits) {
    const whole = splits.splits.find((s) => s[0] === id && s[1] === 8192 && s[2] === 0);
    const table = headers.find((h) => h.model === id && h.tableBytes)?.tableBytes || 0;
    const model = withFile(id, (whole[3][0] + whole[4][0]) * MiB, table);
    const x = expertLayers(model);
    const k = x.layers.filter((i) => i < cpuMoe).length;
    const llama = (onCard[0] + onCard[1] + onCard[2]) / 1024;
    const s = k === 0
      ? { cardUsedGB: simulate(model, card('RTX 4090'), ctx, { weightBpw: Q4, kvBits: 16 }).used }
      : simulateOffload(model, card('RTX 4090'), ctx, { weightBpw: Q4, kvBits: 16 }, { layers: k });
    const ours = s.cardUsedGB - card('RTX 4090').reserveGB;
    const label = `${id} at ${ctx}, --n-cpu-moe ${cpuMoe}: ${ours.toFixed(2)} vs llama.cpp ${llama.toFixed(2)} GiB`;
    assert.ok(ours >= llama, label);
    assert.ok(ours <= llama * 1.03 + 4, label); // 넉넉해도 여기까지
    // RAM: 옮긴 전문가 + 낱말 표(4 GiB가 넘으면 파일에서 읽지만 llama.cpp는 이 칸에 적는다). 토큰 임베딩(1.2 GiB까지)은 10 GB 여유 안에 있다
    const ram = k && s.ramWeightsGB + (s.tableOnDiskGB || 0);
    if (k) assert.ok(ram + 1.2 >= inRam[0] / 1024, `${label} · RAM ${ram.toFixed(2)} vs ${(inRam[0] / 1024).toFixed(2)}`);
  }
});

test('실행: 전문가를 RAM에 두고 실제로 끝까지 돈 51건을 "안 돌아감"이라고 하지 않는다 (RAM 크기는 보고에 없어 64 GB로 묻는다)', () => {
  assert.equal(runs.length, 51);
  let onCard = 0;
  for (const [gpu, name, tier, ctx] of runs) {
    const device = card(gpu);
    const q = { weightBpw: bpwOf(tier), kvBits: 16 };
    const s = simulateOffload(byName(name), device, ctx, q, { systemRamGB: 64 });
    if (s === null) { assert.notEqual(simulate(byName(name), device, ctx, q).verdict, 'no', `${gpu} ${name} ${ctx}`); onCard++; } else assert.equal(s.verdict, 'yes', `${gpu} ${name} ${ctx}: ${JSON.stringify(s)}`);
  }
  assert.equal(onCard, 3); // 카드만으로 들어가는 것 — README가 나눠 적는다
});

test('llama.cpp 저자의 gpt-oss 안내와 어긋나지 않는다', () => {
  // https://github.com/ggml-org/llama.cpp/discussions/15396
  const q = { weightBpw: Q4, kvBits: 16 };
  const moe = (name, gpu, ctx, env) => simulateOffload(byName(name), card(gpu, env), ctx, q).cpuMoe;
  // 16GB 카드 120B 32K: "--n-cpu-moe 32" (배치 4096) · 8GB 카드: 35 (배치 2048) — 기본 배치 512에서는 그보다 많이 옮길 까닭이 없다
  assert.ok(moe('gpt-oss-120b', 'RTX 4060 Ti 16GB', 32768) <= 32);
  assert.ok(moe('gpt-oss-120b', 'RTX 4060', 32768) <= 36);
  // "20b, 32k context, 16 layers on the CPU": RTX 2060 8GB급
  assert.ok(moe('gpt-oss-20b', 'RTX 4060', 32768) <= 16);
  // RTX 5090, 전체 문맥, 화면을 함께 쓰는 윈도우: "good --n-cpu-moe 21, bad 20" — 20 이하로 답하면 저자가 넘친다고 확인한 배치다
  assert.ok(moe('gpt-oss-120b', 'RTX 5090', 131072, 'windows-display') >= 21);
});

test('손계산: RTX 4090 한 장과 gpt-oss-120b, 문맥 8K', () => {
  const s = simulateOffload(byName('gpt-oss-120b'), card('RTX 4090'), 8192, { weightBpw: Q4, kvBits: 16 }, { systemRamGB: 64 });
  const whole = simulate(byName('gpt-oss-120b'), card('RTX 4090'), 8192, { weightBpw: Q4, kvBits: 16 });
  // 전문가 한 층 = 128 × 3 × 2880 × 2880 = 3,185,049,600개. 전문가가 아닌 몫 = 체크포인트 116,829,156,672개 − 36층
  const layer = 3185049600;
  assert.equal(expertLayers(byName('gpt-oss-120b')).paramsPerLayer, layer);
  // 카드에 남는 몫 = unsloth Q4_K_M 62,768,723,552 B − 토큰 임베딩 398,154,240 B − 전문가 1,696,481,280 × 36층
  const others = 62768723552 - 398154240 - 1696481280 * 36;
  assert.equal(others, 1297243232);
  const average = (whole.param * GiB - others) / 36;
  const k = s.layers;
  assert.ok(Math.abs(s.cardWeightsGB - (whole.param - (k - 1) * average / GiB)) < 1e-9);
  // 카드에는 옮긴 층의 전문가 텐서가 둘까지(한 층의 2/3) 잠깐 올라온다: 텐서 둘 + 전문가 4개 × 텐서 3개 × 배치 512 × 폭 2880 × 4바이트 + 여유 64 MiB.
  // 마스크 8 MiB(8192 × 512 × 2), 캐시 315 MiB(llama.cpp가 이 문맥에서 잡는 값), 카드 예약 0.6 GiB
  const copy = (1696481280 + 564019200) / 2 + 4 * 3 * 512 * 2880 * 4 + 64 * MiB; // 가장 큰 층과 가장 큰 텐서의 평균 = 텐서 둘
  const expected = s.cardWeightsGB + (copy + 8 * MiB + 315 * MiB) / GiB + 0.6;
  assert.ok(Math.abs(s.cardUsedGB - expected) < 0.002, `${s.cardUsedGB} vs ${expected}`);
  assert.ok(s.cardUsedGB <= 24 && s.cardUsedGB > 24 - 1.6, '한 층만 덜 옮겨도 넘치는 가장 작은 수');
  assert.equal(s.cpuMoe, k);
  assert.equal(s.ramReserveGB, 10);
  assert.ok(Math.abs(s.ramNeededGB - (s.ramWeightsGB + 10)) < 1e-9);
  assert.equal(s.verdict, 'yes');
});

test('RAM이 모자라면 안 돌아간다고 하고, 까닭을 나눠 말한다', () => {
  const q = { weightBpw: Q4, kvBits: 16 };
  const short = simulateOffload(byName('gpt-oss-120b'), card('RTX 4090'), 8192, q, { systemRamGB: 32 });
  assert.equal(short.verdict, 'no');
  assert.equal(short.reason, 'ram');
  const tiny = simulateOffload(byName('GLM-5.3'), card('RTX 4060'), 8192, q, { systemRamGB: 1024 });
  assert.equal(tiny.verdict, 'no');
  assert.equal(tiny.reason, 'card'); // 전문가를 다 옮겨도 나머지가 카드에 안 들어간다
  const unknown = simulateOffload(byName('gpt-oss-120b'), card('RTX 4090'), 8192, q);
  assert.equal(unknown.verdict, null); // RAM을 모르면 필요한 양만 말한다
  assert.ok(unknown.ramNeededGB > 40 && unknown.ramNeededGB < 64);
  for (const bad of [0, -1, NaN, Infinity, '32']) assert.throws(() => simulateOffload(byName('gpt-oss-120b'), card('RTX 4090'), 8192, q, { systemRamGB: bad }), /system RAM/);
});

test('카드에 남는 층이 앞쪽 조밀한 층만큼 밀린다 — --n-cpu-moe는 층 번호로 센다', () => {
  // GLM-4.7-Flash는 첫 층에 전문가가 없다: 전문가 층 k개를 옮기려면 k + 1
  const s = simulateOffload(byName('GLM-4.7-Flash'), card('RTX 4060'), 8192, { weightBpw: Q4, kvBits: 16 });
  assert.equal(s.cpuMoe, s.layers + 1);
  // Nemotron은 52층 가운데 23층에만 전문가가 있다
  const n = simulateOffload(byName('Nemotron-Cascade-3-30B-A3B'), card('RTX 4060'), 8192, { weightBpw: Q4, kvBits: 16 });
  assert.equal(n.cpuMoe, expertLayers(byName('Nemotron-Cascade-3-30B-A3B')).layers[n.layers - 1] + 1);
});

test('계산하지 않는 경우: 카드만으로 들어감 · 전문가 없는 모델 · 맥 · 여러 장 · 통합 메모리 · 구조를 모르는 표', () => {
  const q = { weightBpw: Q4, kvBits: 16 };
  assert.equal(simulateOffload(byName('gpt-oss-20b'), card('RTX 4090'), 8192, q), null);
  assert.equal(simulateOffload(byName('Gemma 4 31b'), card('RTX 4060'), 8192, q), null);
  assert.equal(simulateOffload(byName('gpt-oss-120b'), 32, 8192, { weightBpw: 4, kvBits: 16 }), null);
  assert.equal(simulateOffload(byName('gpt-oss-120b'), combineGpus([card('RTX 3060 12GB').gpu, card('RTX 3060 12GB').gpu]), 8192, q), null);
  assert.equal(simulateOffload(byName('DeepSeek-V4.1-Flash-1214'), card('RTX 4090'), 8192, q), null);
  const spark = GPUS.find((g) => g.unifiedMemory && !g.count);
  assert.equal(simulateOffload(byName('Qwen 3.8 2.4T-A95B'), gpuDevice(spark), 8192, q), null);
});

test('카드에 남는 몫과 한 번에 복사하는 몫은 읽은 공개 파일 가운데 가장 큰 값이다 — 모양이 같은 행은 함께 쓴다', () => {
  const shape = (m) => JSON.stringify([m.hiddenSize, m.experts.count, m.experts.width, m.experts.others]);
  const largest = {};
  for (const f of headers) {
    const row = byId(f.model);
    const tied = f.model.startsWith('google/gemma'); // 출력층이 토큰 임베딩과 같은 텐서라 카드에 있어야 한다
    const rest = f.fileBytes - f.tableBytes - spread(f.layerBytes).reduce((sum, b) => sum + b, 0) - (tied ? 0 : f.tokenEmbeddingBytes);
    const main = spread(f.layerBytes).slice(0, expertLayers(row).layers.length);
    const pair = row.experts.parts === 2 ? Math.max(...main) : Math.floor((Math.max(...main) + f.largestTensor) / 2);
    const inRam = main.reduce((sum, b) => sum + b, 0) + f.tokenEmbeddingBytes;
    const key = `${shape(row)} ${f.tier}`;
    largest[key] = [rest, pair, inRam].map((bytes, i) => Math.max(largest[key]?.[i] || 0, bytes));
  }
  let stored = 0;
  for (const m of LOCAL_MODELS.filter((x) => x.ggufRamSplit)) {
    for (const [tier, stored3] of Object.entries(m.ggufRamSplit)) {
      const [bytes] = stored3;
      // DeepSeek-V4-Pro는 출시 4비트를 더 큰 정밀도로 다시 만든 파일만 읽었다 — RAM 몫은 출시 크기로 센다
      assert.deepEqual(stored3, largest[`${shape(m)} ${tier}`].slice(0, m.name === 'DeepSeek-V4-Pro' ? 2 : 3), `${m.name} ${tier}`);
      assert.ok(bytes * 8 <= m.experts.others * 9.5, `${m.name} ${tier}: ${((bytes * 8) / m.experts.others).toFixed(2)} bits`); // 모르는 단계에 쓰는 상한이 이것보다 작지 않다
      stored++;
    }
  }
  assert.ok(stored >= 30, String(stored));
  // 상한 9.5비트는 읽은 모든 파일에서 성립한다(F16 파일만 16비트)
  for (const f of headers.filter((h) => h.tier !== 'F16')) {
    const m = byId(f.model);
    const draft = spread(f.layerBytes).slice(expertLayers(m).layers.length);
    const rest = f.fileBytes - f.tableBytes - spread(f.layerBytes).reduce((sum, b) => sum + b, 0) - (f.model.startsWith('google/gemma') ? 0 : f.tokenEmbeddingBytes);
    if (!draft.length) assert.ok(rest * 8 <= m.experts.others * 9.5, `${f.repo} ${f.tier}: ${((rest * 8) / m.experts.others).toFixed(2)} bits`);
  }
});

const BIN = new URL('../bin/fitllm.mjs', import.meta.url).pathname;
const cli = (...args) => { const r = spawnSync(process.execPath, [BIN, ...args], { encoding: 'utf8' }); return { code: r.status, out: r.stdout + r.stderr }; };

test('명령: --system-ram을 주면 카드 + RAM으로 답하고, 종료 코드도 그 답을 따른다', () => {
  const ok = cli('gpt-oss-120b', '--gpu', 'RTX 4090', '--system-ram', '64');
  assert.equal(ok.code, 0, ok.out);
  assert.match(ok.out, /--n-cpu-moe \d+/);
  assert.match(ok.out, /RAM/);
  const short = cli('gpt-oss-120b', '--gpu', 'RTX 4090', '--system-ram', '32');
  assert.equal(short.code, 1, short.out);
  const json = JSON.parse(cli('gpt-oss-120b', '--gpu', 'RTX 4090', '--system-ram', '64', '--json').out);
  assert.equal(json.verdict, 'no'); // 카드 한 장에 다 올리는 답은 그대로다
  assert.equal(json.offload.verdict, 'yes');
  assert.ok(json.offload.cpuMoe >= 18 && json.offload.cpuMoe <= 30, JSON.stringify(json.offload));
});

test('명령: --system-ram이 없으면 종료 코드는 그대로 1이고, 필요한 RAM을 한 줄로 알려 준다', () => {
  const r = cli('gpt-oss-120b', '--gpu', 'RTX 4090');
  assert.equal(r.code, 1);
  assert.match(r.out, /64 GB of system RAM/);
  const dense = cli('Gemma 4 31b', '--gpu', 'RTX 4060');
  assert.equal(dense.code, 1);
  assert.doesNotMatch(dense.out, /n-cpu-moe/);
});

test('명령: --system-ram을 잘못 쓰면 답하지 않는다', () => {
  for (const bad of ['0', '-4', 'abc', '16GB?']) assert.equal(cli('gpt-oss-120b', '--gpu', 'RTX 4090', '--system-ram', bad).code, 2, bad);
  assert.equal(cli('gpt-oss-120b', '--mac', '64', '--system-ram', '64').code, 2); // 맥은 메모리가 하나다
});

test('붙여넣은 링크도 같은 길로 간다 — 구조는 원본, 크기는 파일', () => {
  const id = 'someone/Qwen3.6-35B-A3B-GGUF';
  const f = headers.find((h) => h.model === 'Qwen/Qwen3.6-35B-A3B' && h.tier === 'UD-Q2_K_XL');
  const model = modelFromHfRepo({ id, builds: { kind: 'gguf', baseId: 'Qwen/Qwen3.6-35B-A3B', files: { Q2_K_XL: { bytes: f.fileBytes } } } });
  assert.deepEqual(expertLayers(model), expertLayers(byName('Qwen 3.6 35B-A3B')));
  const s = simulateOffload(model, card('RTX 4060', 'windows-display'), 32768, { weightBpw: bpwOf('Q4_K_M'), kvBits: 16 }, { systemRamGB: 32 });
  assert.equal(s?.verdict ?? 'card alone', 'yes');
});

test('명령: 파일에서 바로 읽는 표가 있으면 크기와 빠른 SSD를 함께 말한다 — RAM으로 세지 않은 몫을 숨기지 않는다', () => {
  // Qwen3.8-Flash-Next Q4_K_M: per_layer_token_embd 35,200,168,960 B = 32.8 GiB. llama.cpp는 4 GiB가 넘는 표를 파일에서 읽는다(--lazy-mode auto)
  const ok = cli('Qwen3.8-Flash-Next', '--gpu', 'RTX 4060', '--system-ram', '96');
  assert.equal(ok.code, 0, ok.out);
  assert.match(ok.out, /32\.8 GB of the file \(a lookup table\) is read from disk while it runs, so keep it on a fast SSD/);
  const alone = cli('Qwen3.8-Flash-Next', '--gpu', 'RTX 4060');
  assert.equal(alone.code, 1);
  assert.match(alone.out, /it runs in a PC with 96 GB of system RAM and a fast SSD/);
  assert.equal(JSON.parse(cli('Qwen3.8-Flash-Next', '--gpu', 'RTX 4060', '--system-ram', '96', '--json').out).offload.tableOnDiskGB, 32.78);
  // 표가 없는 모델과 4 GiB보다 작은 표는 그런 말을 하지 않는다
  for (const name of ['gpt-oss-120b', 'GLM-4.7-Flash']) assert.doesNotMatch(cli(name, '--gpu', 'RTX 4060', '--system-ram', '96').out, /SSD, |fast SSD/, name);
});

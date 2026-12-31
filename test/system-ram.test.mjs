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

test('카드 쪽: 어떤 공개 파일에서 몇 층을 옮겨도, 카드에 남는 가중치를 실제보다 작게 세지 않는다', () => {
  for (const f of headers) {
    const tier = f.tier === 'F16' ? 'FP16' : 'Q4_K_M'; // 이름이 아니라 크기로 센다 — F16 파일만 나머지 텐서가 16비트다
    const model = withFile(f.model, f.fileBytes, f.tableBytes, tier);
    const real = spread(f.layerBytes);
    const n = expertLayers(model).layers.length;
    let moved = 0;
    for (let k = 1; k <= n; k++) {
      moved += real[k - 1];
      const stays = f.fileBytes - f.tableBytes - moved;
      const s = simulateOffload(model, card('RTX 4090'), 8192, { weightBpw: bpwOf(tier), kvBits: 16 }, { layers: k });
      assert.ok(s.cardWeightsGB * GiB >= stays, `${f.repo} ${f.tier}, ${k}/${n}: ${(s.cardWeightsGB).toFixed(2)} < real ${(stays / GiB).toFixed(2)} GiB`);
      // 넉넉해도 한 층 + 전문가가 아닌 몫의 정밀도 차이까지다
      const slack = Math.max(...real) + 0.75 * (moved / k) + (f.elements - expertLayers(model).paramsPerLayer * n) * (9 / 8);
      assert.ok(s.cardWeightsGB * GiB <= stays + slack, `${f.repo} ${f.tier}, ${k}/${n}: too cautious by ${((s.cardWeightsGB * GiB - stays) / GiB).toFixed(2)} GiB`);
    }
  }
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
    // RAM: 옮긴 전문가 + 낱말 표. 토큰 임베딩(1.2 GiB까지)은 10 GB 여유 안에 있다
    if (k) assert.ok(s.ramWeightsGB + 1.2 >= inRam[0] / 1024, `${label} · RAM ${s.ramWeightsGB.toFixed(2)} vs ${(inRam[0] / 1024).toFixed(2)}`);
  }
});

test('실행: 전문가를 RAM에 두고 실제로 끝까지 돈 51건을 "안 돌아감"이라고 하지 않는다', () => {
  assert.equal(runs.length, 51);
  for (const [gpu, name, tier, ctx] of runs) {
    const device = card(gpu);
    const q = { weightBpw: bpwOf(tier), kvBits: 16 };
    const s = simulateOffload(byName(name), device, ctx, q, { systemRamGB: 64 });
    if (s === null) assert.notEqual(simulate(byName(name), device, ctx, q).verdict, 'no', `${gpu} ${name} ${ctx}`);
    else assert.equal(s.verdict, 'yes', `${gpu} ${name} ${ctx}: ${JSON.stringify(s)}`);
  }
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
  const others = 116829156672 - 36 * layer;
  const average = (whole.param * GiB - others * 9 / 8) / 36; // 전문가가 아닌 몫을 9비트로 다 빼고 남은 것을 36층에 나눈 값
  const k = s.layers;
  assert.ok(Math.abs(s.cardWeightsGB - (whole.param - (k - 0.75) * average / GiB)) < 1e-9);
  // 카드에는 옮긴 층의 전문가 한 층이 잠깐 올라온다: 층 하나 + 전문가 4개 × 텐서 3개 × 배치 512 × 폭 2880 × 4바이트 + 여유 64 MiB.
  // 마스크 8 MiB(8192 × 512 × 2), 캐시 315 MiB(llama.cpp가 이 문맥에서 잡는 값), 카드 예약 0.6 GiB
  const copy = layer * (whole.param * GiB) / 116829156672 + 4 * 3 * 512 * 2880 * 4 + 64 * MiB;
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

test('낱말 표도 RAM에 든다 — Qwen4는 표 11.5 GB를 함께 센다', () => {
  const s = simulateOffload(byName('Qwen4-35B-A3B'), card('RTX 4060'), 8192, { weightBpw: Q4, kvBits: 16 });
  const whole = simulate(byName('Qwen4-35B-A3B'), card('RTX 4060'), 8192, { weightBpw: Q4, kvBits: 16 });
  assert.ok(whole.pleOffloadGB > 10);
  assert.ok(s.ramWeightsGB > whole.pleOffloadGB);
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

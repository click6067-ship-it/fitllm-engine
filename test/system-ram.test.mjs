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
// 전문가 모델의 표에 적힌 파일 전부 — 이름으로 물으면 세는 것 · 가장 큰 것 · 가장 작은 것 · Ollama의 것
const listedFiles = LOCAL_MODELS.filter((m) => m.experts).flatMap((m) => [
  ...Object.entries(m.ggufFiles || {}).flatMap(([tier, listed]) => Object.entries(listed).map(([kind, file]) => ({ m, tier, kind, file, split: m.ggufRamSplit?.[tier]?.[kind] }))),
  ...(m.ollama ? [{ m, ...m.ollama }] : []),
]);
const spread = (rle) => rle.flatMap(([bytes, n]) => Array(n).fill(bytes));
// 머리글에서 읽은 파일 하나 → 본체의 전문가 층(real) · 전문가를 다 옮겨도 카드에 남는 몫(rest). 파일 끝에 초안용(MTP) 층이 붙어 있기도 한데, 켜지 않으면 올라가지 않는다
// (llamacpp-own-numbers.test.mjs의 GLM-5.2·GLM-5.3-Flash) — Hy3만 늘 카드에 올린다(llamacpp-memory 픽스처: 카드 173,390 MiB = 초안용 층까지 전부).
const sum = (list) => list.reduce((a, b) => a + b, 0);
const partsOf = (f) => {
  const real = spread(f.layerBytes);
  const draft = sum(real.splice(expertLayers(byId(f.model)).layers.length));
  const tied = f.model.startsWith('google/gemma'); // 출력층이 토큰 임베딩과 같은 텐서라 카드에도 있어야 한다
  return { real, draft, rest: f.fileBytes - f.tableBytes - sum(real) - (f.model === 'tencent/Hy3' ? 0 : draft) - (tied ? 0 : f.tokenEmbeddingBytes) };
};
// 끝의 몇 층만 두 배쯤 큰 파일: Laguna S 2.1 Q4_K_M(poolside · Ollama)과 Ollama의 Inkling 2 Mini. 층마다의 크기가 표에 있어 "읽지 못한 파일"로 셀 일이 없다
const LAST_LAYERS_LARGER = [96031829760, 17627940768];
// 이 파일을 그 모델의 공식 구조에 붙인 것 — 붙여넣은 링크가 만드는 모델과 같다
const Q4 = bpwOf('Q4_K_M');
const withFile = (id, bytes, table, tier = 'Q4_K_M') => ({ ...byId(id), builds: { kind: 'gguf', baseId: id, files: { [tier]: { bytes, ...(table ? { tableBytes: table } : {}) } } } });

test('구조: 전문가 층의 위치와 크기가 공개 GGUF 머리글과 같다', () => {
  assert.equal(headers.length, 207);
  // 표에 적힌 전문가 모델의 파일(이름으로 물으면 세는 것 · 가장 큰 것 · 가장 작은 것)은 하나도 빠짐없이 머리글을 읽었다
  for (const { m, tier, file: [repo, bytes] } of listedFiles) assert.ok(headers.some((f) => f.repo === repo && f.fileBytes === bytes), `${m.name} ${tier} ${repo}`);
  for (const f of headers) {
    const row = byId(f.model);
    const x = expertLayers(row);
    assert.ok(x, `${row.name} has no expert layers`);
    const inFile = f.listed ? f.layers : Array.from({ length: f.layers[1] - f.layers[0] + 1 }, (_, i) => f.layers[0] + i);
    // GGUF에는 초안용(MTP) 층이 맨 뒤에 하나 더 붙기도 한다 — 본체의 층만 견준다
    assert.deepEqual(x.layers, inFile.slice(0, x.layers.length), `${row.name} · ${f.repo} ${f.tier}`);
    assert.ok(inFile.length - x.layers.length <= 1, `${row.name}: ${inFile.length} layers in the file, ${x.layers.length} here`);
    // 끝자리까지 같다. gpt-oss는 전문가마다 바이어스 셋, Gemma 4는 전문가마다 배율 하나, unsloth의 Inkling은 배율 둘이 더 있다
    // Ollama의 Flint(NVFP4)는 전문가마다 배율 셋이 더 있다
    const extra = f.tier === 'NVFP4' ? [3 * row.experts.count] : row.name.startsWith('gpt-oss') ? [3 * row.experts.count * row.experts.width] : row.name.startsWith('Gemma 4') ? [row.experts.count] : f.repo === 'unsloth/Inkling-2-Mini-GGUF' ? [0, 2 * row.experts.count] : [0];
    assert.deepEqual(f.expertParams, extra.map((n) => x.paramsPerLayer + n), `${row.name} · ${f.repo}`);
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

test('머리글을 읽지 못한 파일: 어떤 공개 파일에서 몇 층을 옮겨도, 카드에 남는 가중치와 RAM으로 간 전문가를 실제보다 작게 세지 않는다', () => {
  for (const f of headers) {
    if (LAST_LAYERS_LARGER.includes(f.fileBytes)) continue;
    const tier = f.tier === 'F16' ? 'FP16' : 'Q4_K_M'; // 이름이 아니라 크기로 센다 — F16 파일만 나머지 텐서가 16비트다
    const model = withFile(f.model, f.fileBytes, f.tableBytes, tier);
    const n = expertLayers(model).layers.length;
    const { real, draft, rest } = partsOf(f);
    for (let k = 1, moved = 0; k <= n; k++) {
      moved += real[k - 1];
      const stays = rest + sum(real) - moved;
      const s = simulateOffload(model, card('RTX 4090'), 8192, { weightBpw: bpwOf(tier), kvBits: 16 }, { layers: k });
      assert.equal(s.upperBound, true);
      // 카드에 올라가지 않는 나머지(초안용 층의 작은 텐서, 토크나이저가 든 머리글)는 64 MiB까지 봐준다
      assert.ok(s.cardWeightsGB * GiB + 64 * MiB >= stays, `${f.repo} ${f.tier}, ${k}/${n}: ${(s.cardWeightsGB).toFixed(2)} < real ${(stays / GiB).toFixed(2)} GiB`);
      assert.ok(s.ramWeightsGB * GiB >= moved, `${f.repo} ${f.tier}, ${k}/${n}: RAM ${s.ramWeightsGB.toFixed(2)} < real ${(moved / GiB).toFixed(2)} GiB`);
      // 다 옮기면 여유로 얹는 층이 없다 — 늘 RAM에 있는 토큰 임베딩까지 세야 상한이다(lmstudio-community의 Gemma 4 26B: 14.16이라 답했는데 14.66)
      if (k === n) assert.ok(s.ramWeightsGB * GiB >= moved + f.tokenEmbeddingBytes, `${f.repo} ${f.tier}: RAM ${s.ramWeightsGB.toFixed(2)} < experts + embedding ${((moved + f.tokenEmbeddingBytes) / GiB).toFixed(2)}`);
      // 넉넉해도 고르지 않은 몫(전체의 1/16 + 옮긴 만큼의 정밀도 차이)과 전문가가 아닌 몫의 상한까지다
      const slack = draft + f.tokenEmbeddingBytes + (n / 16 + 1) * Math.max(...real) + moved / k + (f.elements - expertLayers(model).paramsPerLayer * n) * (17.1 / 8);
      assert.ok(s.cardWeightsGB * GiB <= stays + slack, `${f.repo} ${f.tier}, ${k}/${n}: too cautious by ${((s.cardWeightsGB * GiB - stays) / GiB).toFixed(2)} GiB`);
    }
  }
});

test('목록 모델: 세는 파일 · 가장 큰 파일 · Ollama 파일의 배치는 머리글의 층별 크기 그대로다', () => {
  let checked = 0;
  for (const { m, tier, file, split, kind } of listedFiles) {
    if (kind === 'smallest') { assert.equal(split, undefined); continue; } // 권하기만 하는 파일이라 배치를 적어 두지 않는다 — 붙여넣으면 머리글을 읽는다
    const f = headers.find((h) => h.repo === file[0] && h.fileBytes === file[1]);
    const { real, rest } = partsOf(f);
    const model = { ...m, ggufFiles: { [tier]: { counted: file } }, ggufRamSplit: { [tier]: { counted: split } } };
    for (let k = 1, moved = 0; k <= real.length; k++) {
      moved += real[k - 1];
      const s = simulateOffload(model, card('RTX 4090'), 8192, { weightBpw: bpwOf(tier), kvBits: 16 }, { layers: k });
      assert.ok(!('upperBound' in s), `${m.name} ${tier} ${file[0]}`);
      assert.ok(Math.abs(s.cardWeightsGB * GiB - (rest + sum(real) - moved)) < 8, `${f.repo} ${tier}, ${k}: card ${s.cardWeightsGB.toFixed(2)}`);
      assert.ok(Math.abs(s.ramWeightsGB * GiB - (moved + f.tokenEmbeddingBytes)) < 8, `${f.repo} ${tier}, ${k}: RAM ${s.ramWeightsGB.toFixed(2)}`);
      checked++;
    }
  }
  assert.ok(checked >= 7300, String(checked));
  for (const bytes of LAST_LAYERS_LARGER) assert.ok(listedFiles.some((x) => x.file[1] === bytes && x.split), `${bytes}`);
});

test('층마다 크기가 크게 다른 파일: poolside의 Laguna S 2.1 Q4_K_M은 마지막 8개 층만 16비트다 — 앞 39층을 옮겨도 카드에 36 GiB가 남는다', () => {
  const m = byName('Laguna S 2.1');
  const [repo, bytes] = m.ggufFiles.Q4_K_M.largest;
  assert.equal(repo, 'poolside/Laguna-S-2.1-GGUF');
  const big = { ...m, ggufFiles: { Q4_K_M: { counted: m.ggufFiles.Q4_K_M.largest } }, ggufRamSplit: { Q4_K_M: { counted: m.ggufRamSplit.Q4_K_M.largest } } };
  const q = { weightBpw: Q4, kvBits: 16 };
  const at = (k) => simulateOffload(big, card('RTX 4090'), 8192, q, { layers: k }).cardWeightsGB;
  assert.ok(Math.abs(at(39) - at(47) - (8 * 4831838208) / GiB) < 1e-6, `${at(39)} − ${at(47)}`);
  assert.ok(Math.abs(at(1) - at(39) - (38 * 1358954496) / GiB) < 1e-6, `${at(1)} − ${at(39)}`);
  // 24 GB 카드에는 47층 가운데 거의 다 옮겨야 하고, 이름으로 물은 답(bartowski의 파일)은 그 사실을 따로 알려 준다
  const s = simulateOffload(m, card('RTX 4090'), 8192, q, { systemRamGB: 64 });
  assert.equal(s.verdict, 'yes');
  assert.equal(s.largest.repo, repo);
  assert.equal(s.largest.sizeGB, bytes / GiB);
  assert.equal(s.largest.verdict, 'no');
  assert.equal(s.largest.reason, 'ram');
  assert.ok(s.largest.layers >= 44 && s.largest.ramNeededGB > 80, JSON.stringify(s.largest));
});

// llama.cpp에 준 파일의 머리글(픽스처의 파일 이름 → 저장소와 단계)
const SPLIT_FILES = {
  'Qwen/Qwen3.6-35B-A3B': ['unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 'Q4_K_M'], // 준 파일은 초안용 층이 없는 쪽이고, 본체의 텐서는 같다 — 층을 옮기지 않을 때(0)는 그 층을 뺀 크기로 견준다
  'google/gemma-4-26B-A4B-it': ['unsloth/gemma-4-26B-A4B-it-GGUF', 'Q4_K_M'],
  'openai/gpt-oss-120b': ['ggml-org/gpt-oss-120b-GGUF', 'Q4_K_M'],
  'openai/gpt-oss-20b': ['ggml-org/gpt-oss-20b-GGUF', 'Q4_K_M'],
  'deepseek-ai/DeepSeek-V4-Flash': ['unsloth/DeepSeek-V4-Flash-GGUF', 'UD-Q2_K_XL'],
  'Qwen/Qwen4-35B-A3B': ['unsloth/Qwen4-35B-A3B-GGUF', 'Q4_K_M'],
};
test('카드와 RAM: llama.cpp가 스스로 계산한 72개 배치 — 가중치는 같고, 카드 전체는 작게 답하지 않는다', () => {
  assert.equal(splits.splits.length, 72);
  let widest = 0;
  for (const [id, ctx, cpuMoe, onCard, inRam] of splits.splits) {
    const f = headers.find((h) => h.repo === SPLIT_FILES[id][0] && h.tier === SPLIT_FILES[id][1]);
    const { real, draft, rest } = partsOf(f);
    const model = withFile(id, f.fileBytes - draft, f.tableBytes);
    model.builds.files.Q4_K_M.inputTableBytes = f.model.startsWith('google/gemma') ? 0 : f.tokenEmbeddingBytes;
    model.builds.files.Q4_K_M.ramSplit = [rest, f.largestTensor, f.tokenEmbeddingBytes, real.flatMap((bytes) => [bytes, 1])];
    const k = expertLayers(model).layers.filter((i) => i < cpuMoe).length;
    const s = simulateOffload(model, card('RTX 4090'), ctx, { weightBpw: Q4, kvBits: 16 }, { layers: k });
    const label = `${id} at ${ctx}, --n-cpu-moe ${cpuMoe}`;
    const weights = s.cardWeightsGB * 1024 - onCard[0];
    assert.ok(weights >= -1 && weights <= 64, `${label}: card weights ${weights.toFixed(0)} MiB off`); // 토크나이저가 든 머리글과 초안용 층의 작은 텐서만큼 넉넉하다
    const ram = (s.ramWeightsGB + (s.tableOnDiskGB || 0)) * 1024 - inRam[0]; // 낱말 표는 4 GiB가 넘으면 파일에서 읽지만 llama.cpp는 이 칸에 적는다
    assert.ok(Math.abs(ram) <= 2, `${label}: RAM ${ram.toFixed(0)} MiB off`);
    const over = s.cardUsedGB - card('RTX 4090').reserveGB - sum(onCard) / 1024;
    assert.ok(over >= 0, `${label}: ${over.toFixed(2)} GiB below llama.cpp`);
    widest = Math.max(widest, over);
  }
  // 가장 넉넉한 것은 DeepSeek-V4-Flash에서 한 층만 옮길 때다 — 복사하는 자리를 늘 텐서 둘로 본다. 그 밖에는 0.75 GiB 안이다
  assert.ok(widest < 1.25, `${widest.toFixed(2)} GiB above llama.cpp`);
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
  assert.equal(onCard, 6); // 카드만으로도 들어간다고 답하는 것(12 GB 카드 세 종의 gpt-oss-20b, 512와 4,608 토큰: "빠듯") — README가 나눠 적는다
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
  // 전문가 한 층 = 128 × 3 × 2880 × 2880 = 3,185,049,600개 → 출시 4비트로 1,696,481,280 B
  assert.equal(expertLayers(byName('gpt-oss-120b')).paramsPerLayer, 3185049600);
  // 카드에 남는 몫 = 공식 파일(ggml-org) 63,387,346,208 B − 토큰 임베딩 615,329,280 B − 전문가 1,696,481,280 × 36층
  const layer = 1696481280;
  const others = 63387346208 - 615329280 - layer * 36;
  assert.equal(others, 1698690848);
  // 카드에는 옮긴 층의 전문가 텐서가 둘까지(한 층의 2/3) 잠깐 올라온다: 텐서 둘 + 전문가 4개 × 텐서 3개 × 배치 512 × 폭 2880 × 4바이트 + 여유 64 MiB.
  // 마스크 8 MiB(8192 × 512 × 2), 캐시 315 MiB(llama.cpp가 이 문맥에서 잡는 값), 카드 예약 0.6 GiB
  const copy = (layer + 564019200) / 2 + 4 * 3 * 512 * 2880 * 4 + 64 * MiB; // 한 층과 가장 큰 텐서의 평균 = 텐서 둘
  const used = (k) => (others + (36 - k) * layer + copy + 8 * MiB + 315 * MiB) / GiB + 0.6;
  const k = [...Array(37).keys()].slice(1).find((n) => used(n) <= 24); // 들어가는 가장 작은 수
  assert.equal(k, 24);
  assert.equal(s.layers, k);
  assert.equal(s.cpuMoe, k);
  assert.ok(Math.abs(s.cardWeightsGB - (others + (36 - k) * layer) / GiB) < 1e-9);
  assert.ok(Math.abs(s.cardUsedGB - used(k)) < 0.002, `${s.cardUsedGB} vs ${used(k)}`);
  // RAM = 옮긴 24층 + 늘 RAM에 있는 토큰 임베딩, 거기에 시스템 몫 10 GB
  assert.ok(Math.abs(s.ramWeightsGB - (k * layer + 615329280) / GiB) < 1e-9);
  assert.equal(s.ramReserveGB, 10);
  assert.ok(Math.abs(s.ramNeededGB - (s.ramWeightsGB + 10)) < 1e-9);
  assert.equal(s.verdict, 'yes');
  // 같은 이름의 가장 큰 파일(Ollama, 65,369,800,832 B)은 나머지 텐서가 16비트다: 카드에 3,138,207,872 B가 남아 1.34 GiB를 더 쓰고, 같은 24층으로 겨우 들어간다
  const { largest } = s;
  assert.deepEqual([largest.repo, largest.layers, largest.verdict], ['ollama.com/library/gpt-oss:120b', 24, 'yes']);
  assert.ok(Math.abs(largest.cardUsedGB - s.cardUsedGB - (3138207872 - others) / GiB) < 1e-6);
  assert.ok(Math.abs(largest.ramNeededGB - s.ramNeededGB - (1158266880 - 615329280) / GiB) < 1e-6);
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

test('층별 크기는 세는 파일마다 있고, 파일을 모르는 단계에 쓰는 상한은 읽은 모든 파일에서 성립한다', () => {
  for (const m of LOCAL_MODELS.filter((x) => x.experts)) {
    for (const [tier, listed] of Object.entries(m.ggufFiles || {})) {
      for (const kind of ['counted', 'largest']) assert.equal(Boolean(m.ggufRamSplit?.[tier]?.[kind]), Boolean(listed[kind]), `${m.name} ${tier} ${kind}`);
    }
  }
  // K-quant 9.5비트, 16비트 파일 17.1비트. 빼는 것은 출시 4비트 전문가를 그대로 두고 나머지를 16비트로 둔 gpt-oss · NemoChonk 파일뿐이다(이름으로 물으면 어느 단계든 파일을 안다)
  const seen = { K: 0, F16: 0 };
  for (const f of headers) {
    const m = byId(f.model);
    const { rest, draft } = partsOf(f);
    if (draft) continue; // 초안용 층의 작은 텐서가 함께 들어 있다
    const bits = (rest * 8) / m.experts.others;
    if (f.tier === 'F16') { assert.ok(bits <= 17.1, `${f.repo} F16: ${bits.toFixed(2)} bits`); seen.F16++; }
    else if (!m.ggufFiles?.Q8_0 || !m.nativeFp4Params) { assert.ok(bits <= 9.5, `${f.repo} ${f.tier}: ${bits.toFixed(2)} bits`); seen.K++; }
  }
  assert.ok(seen.K > 100 && seen.F16 > 12, JSON.stringify(seen));
});

test('파일을 모르는 16비트 단계도 읽은 파일보다 작게 세지 않는다 — 나머지 텐서의 일부를 32비트로 두는 파일이 있다', () => {
  // Serveurperso의 Hy4.1-flash BF16: 전문가가 아닌 몫 13.18 GiB = 17.08비트
  const f = headers.find((h) => h.repo === 'Serveurperso/Hy4.1-flash-GGUF' && h.tier === 'F16');
  const model = { ...byId(f.model), ggufRamSplit: undefined };
  const n = expertLayers(model).layers.length;
  const s = simulateOffload(model, card('RTX PRO 6000 Blackwell'), 8192, { weightBpw: bpwOf('FP16'), kvBits: 16 }, { layers: n });
  const rest = f.fileBytes - f.tableBytes - f.tokenEmbeddingBytes - spread(f.layerBytes).reduce((sum, b) => sum + b, 0);
  assert.ok(s.cardWeightsGB * GiB >= rest, `${s.cardWeightsGB.toFixed(2)} < ${(rest / GiB).toFixed(2)} GiB`);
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

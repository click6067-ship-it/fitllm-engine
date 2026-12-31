// README/CONTRIBUTING 전환-감사 주장 드리프트 가드 — 수치·과장·링크가 코드 실재와 어긋나면 실패.
// (demo.gif 내 문구는 이미지 재생성 비용으로 보류 — 텍스트 표면만 여기서 고정)
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { GPUS } from '../engine.js';

const README = readFileSync(new URL('../README.md', import.meta.url), 'utf8');
const CONTRIB = readFileSync(new URL('../CONTRIBUTING.md', import.meta.url), 'utf8');
const SERVER = readFileSync(new URL('../server.json', import.meta.url), 'utf8');
const CENSUS_GENERATOR = readFileSync(new URL('../census/generate.mjs', import.meta.url), 'utf8');
const CENSUS_MANIFEST = JSON.parse(readFileSync(new URL('../census/manifest.json', import.meta.url), 'utf8'));
const VECTORS = JSON.parse(readFileSync(new URL('../vectors/fit-vectors-v1.json', import.meta.url), 'utf8')).vectors.length;
const CENSUS_VERDICTS = `${CENSUS_MANIFEST.rows.toLocaleString('en-US')} verdicts`; // 산출물에서 유도 — 이전 릴리스 수치 복사 금지

test('README: 낡은/과장 문구 금지', () => {
  for (const banned of [
    'M1–M5', '16 language-neutral', '× 88 GPUs', 'matches real local runs',
    'Every hardware number is cross-verified', '16%2F16',
    // 2.15.0 residency-policy correction: 저장장치 페이징 계열은 PLE 차감 근거가 아니다
    'lazy-or-host-resident', 'read lazily', 'stays host-resident',
    'uses: click6067-ship-it/fitllm-engine@v2.14.1',
  ]) assert.equal(README.includes(banned), false, `금지 문구 잔존: ${banned}`);
  assert.doesNotMatch(README, /every number from official config\.json/i);
  assert.doesNotMatch(SERVER, /exact VRAM|exact.*math/i);
  assert.doesNotMatch(CENSUS_GENERATOR, /every number[^\n]*official/i);
  assert.equal(README.includes('8,000+'), false, `census 수치는 ${CENSUS_VERDICTS} exact`);
});

test('Quick start 첫 예시는 실제로 성공(FITS) 데모 — Gemma 4 12b × RTX 4090 E2E', () => {
  assert.ok(README.includes('npx fitllm "Gemma 4 12b" --gpu "RTX 4090"'), 'Quick start 예시 드리프트');
  const r = spawnSync(process.execPath, [new URL('../bin/fitllm.mjs', import.meta.url).pathname, 'Gemma 4 12b', '--gpu', 'RTX 4090'], { encoding: 'utf8' });
  assert.equal(r.status, 0); // 첫 데모가 TIGHT/실패면 혼란 — exit 0 고정
  assert.match(r.stdout, /✓ FITS/);
  assert.match(r.stdout, /receipt: https:\/\/fitllm\.run\/r\/gemma-4-12b-q4_k_m-on-rtx-4090/);
});

test('README: 현행 사실 필수 표기', () => {
  for (const required of [
    `${VECTORS} language-neutral`, `${GPUS.length} graphics cards`, `× ${CENSUS_MANIFEST.devices} GPUs/Macs`, 'M1–M6', `${VECTORS}%2F${VECTORS}`, CENSUS_VERDICTS,
    'npm install fitllm-engine', '?template=measurement.yml',
    "from 'fitllm-engine'",
    'The CLI, API, and MCP use a curated catalog pinned to official configs.', // 문법 파손 정정문(감사 제안) 고정
  ]) assert.equal(README.includes(required), true, `필수 문구 누락: ${required}`);
  // Quick start가 MCP 섹션보다 위
  assert.ok(README.indexOf('## Quick start') < README.indexOf('## Remote MCP server'));
});

test('measurement 링크는 template 지정 — README·CONTRIBUTING 모두', () => {
  assert.equal(README.includes('labels=measurement)'), false);
  assert.equal(CONTRIB.includes('labels=measurement)'), false);
  assert.ok(CONTRIB.includes('?template=measurement.yml'));
});
test('test_approved_cli_workflows', () => {
  const readme = readFileSync(new URL('../README.md', import.meta.url), 'utf8');
  assert.match(readme, /npx fitllm --top --detect --json/);
  assert.match(readme, /npx fitllm measure/);
  assert.match(readme, /npm run benchmark:accuracy/);
  assert.match(readme, /Hugging Face ID|org\/model/);
  assert.doesNotMatch(readme, /most accurate|#1 accuracy/i);
});

test('README pins three sourced premises and bans a fixed 71x multiplier', () => {
  assert.doesNotMatch(README, /\b71(?:\.1)?\s*(?:x|×)\b/i);
  assert.doesNotMatch(README, /keeps per-layer token embeddings in host RAM/i);
  for (const id of [
    'mla-compressed-latent-cache',
    'ple-llamacpp-non-gpu-residency',
    'mtp-ordinary-generation',
  ]) assert.ok(README.includes(id), `missing structural premise ${id}`);
  // 2.15.0 residency-policy correction: 근거는 pinned llama.cpp의 입력층 host 배치 사실이며 lazy/on-disk 경로는 근거가 아니다
  assert.ok(README.includes('GPU weight memory excludes the verified Gemma 4 PLE tensors only because the pinned llama.cpp/GGUF path assigns the per_layer_token_embd input-layer tensor to CPU/host buffers instead of accelerator memory; that host memory is not budgeted here, and a runtime that loads PLE onto the accelerator invalidates this estimate.'));
  for (const url of [
    'https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json',
    'https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model.cpp',
    'https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-arch.cpp',
    'https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/models/gemma4.cpp',
    'https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model-loader.h',
    'https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model-loader.cpp',
  ]) assert.ok(README.includes(url), `missing pinned PLE source ${url}`);
  assert.ok(README.includes('structuralAssumptions'), 'library example must name the structuralAssumptions export');
});

test('distribution preflight examples stay present and reproducible', () => {
  for (const required of [
    'uses: click6067-ship-it/fitllm-engine@v2.26.0',
    'npx fitllm "Gemma 4 12b" --detect --json --why',
    '&& ollama pull gemma4:12b',
    '&& llama-cli -m',
    'npm run benchmark:differential',
    'npm run benchmark:capture:llmfit -- --binary',
    'architecture_differential_not_runtime_accuracy',
  ]) assert.ok(README.includes(required), `distribution example missing: ${required}`);
});

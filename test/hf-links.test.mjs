// 붙여넣은 Hugging Face 링크 — 저장소를 붙이면 그 저장소에 실제로 있는 파일로 답한다.
// 2.25.0까지 GGUF 저장소는 모두 거절됐고("model size is unavailable"), MLX 저장소는 실제 14.95 GiB를 12.8 GiB로 적었고,
// FP8 저장소(28.75 GiB)는 Q4_K_M 크기로 답했다. 구조는 원본 모델에서, 무게는 고른 파일의 바이트에서 가져온다.
// 기대값은 test/fixtures/hf-repo-listings-2026-12-31.json 의 바이트를 손으로 옮긴 것이다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { calcRuntimeOverhead,
  calcKVCache,
  GPUS, LOCAL_MODELS, calcMaxContext, calcParamMemory, combineGpus, ggufTensorBytes, gpuDevice, hfBuildFor, hfBuilds, hostTableTensor,
  modelArgument, modelFromHfRepo, parseHfConfig, parseHfRef, pickHfBuild, readModelInput, resolveLocalModel, simulate, suggestFix, suggestFixGpu,
} from '../engine.js';
import { fetchHfModel, fetchTableBytes, parseHfId } from '../bin/hf-model.mjs';

const { repos, gemma4_31b_finetune_config: artemis, gemma4_official_configs: gemma4, popular_configs: popular } = JSON.parse(readFileSync(new URL('./fixtures/hf-repo-listings-2026-12-31.json', import.meta.url), 'utf8'));
const GIB = 1024 ** 3;
const card = (name) => gpuDevice(GPUS.find((g) => g.name === name));
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} ≈ ${b}`);
const buildsOf = (id, patch = {}) => hfBuilds({ ...structuredClone(repos[id]), ...patch }, repos[id].config);
const repoModel = (id, patch) => modelFromHfRepo({ id, builds: buildsOf(id, patch) });
const code = (want) => (error) => error.code === want;

test('링크 읽기: 주소·실행 명령·꼬리표를 저장소와 파일 단계로 나눈다', () => {
  const G = 'unsloth/Qwen3.8-27B-GGUF';
  const cases = {
    'Qwen/Qwen3.8-27B': ['Qwen/Qwen3.8-27B', null],
    [`https://huggingface.co/${G}`]: [G, null],
    [`https://huggingface.co/${G}/tree/main?show_file_info=x#top`]: [G, null],
    [`huggingface.co/${G}/`]: [G, null],
    [`${G}/`]: [G, null],
    [`hf.co/${G}:Q4_K_M`]: [G, 'Q4_K_M'],
    [`hf.co/${G}:latest`]: [G, null],
    [`${G}:ud-q4_k_xl`]: [G, 'UD-Q4_K_XL'],
    // 모델 카드의 "Use this model"이 주는 명령
    [`ollama run hf.co/${G}:Q8_0`]: [G, 'Q8_0'],
    [`llama-server -hf ${G}:Q4_K_M`]: [G, 'Q4_K_M'],
    [`llama-cli --hf-repo ${G} -p "hi"`]: [G, null],
    [`docker model run hf.co/${G}:Q4_K_M`]: [G, 'Q4_K_M'],
    'vllm serve "Qwen/Qwen3.8-27B-FP8"': ['Qwen/Qwen3.8-27B-FP8', null],
    'mlx_lm.chat --model "mlx-community/Qwen3.8-27B-4bit"': ['mlx-community/Qwen3.8-27B-4bit', null],
  };
  for (const [input, [id, tier]] of Object.entries(cases)) {
    assert.deepEqual(parseHfRef(input), { id, tier, file: null }, input);
    assert.equal(parseHfId(input), id, input);
  }
  const file = 'Qwen3.8-27B-UD-Q4_K_M.gguf';
  assert.deepEqual(parseHfRef(`https://huggingface.co/${G}/blob/main/${file}`), { id: G, tier: 'UD-Q4_K_M', file });
  assert.deepEqual(parseHfRef(`https://huggingface.co/${G}/resolve/main/BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf?download=true`),
    { id: G, tier: 'BF16', file: 'BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf' });
  for (const bad of ['', 'Qwen 3.8 27B', 'http://huggingface.co/a/b', 'https://example.com/a/b', 'https://huggingface.co.evil.com/a/b', 'https://huggingface.co/a',
    'a/b/c', '../x/y', 'a/b:', 'a/b:Q4 K M', 'hf.co/a/b:$(id)', 'https://huggingface.co/datasets/a/b', 'https://huggingface.co/spaces/a/b', 'ollama run', 'ollama list']) {
    assert.equal(parseHfRef(bad), null, bad);
  }
  // Ollama 이름은 저장소가 아니라 모델 이름이다 — 명령과 주소만 벗긴다
  assert.equal(modelArgument('ollama run qwen3.8:27b'), 'qwen3.8:27b');
  assert.equal(modelArgument('https://ollama.com/library/gpt-oss:20b'), 'gpt-oss:20b');
  assert.equal(modelArgument('Qwen 3.8 27B'), 'Qwen 3.8 27B');
});

test('공식 주소: 목록에 있는 모델은 자기 저장소 ID로 바로 찾는다 (승인이 필요한 저장소도 네트워크 없이)', () => {
  for (const m of LOCAL_MODELS) {
    const ids = (m.aliases || []).filter((a) => a.includes('/'));
    assert.ok(ids.length, `${m.name}에 공식 저장소 ID가 없다`);
    for (const id of ids) assert.equal(resolveLocalModel(id).canonicalName, m.name, id);
  }
  for (const [id, name] of Object.entries({
    'meta-llama/Llama-3.1-8B-Instruct': 'Llama-3.1-8B-Instruct', 'google/gemma-4-31B-it': 'Gemma 4 31b', 'openai/gpt-oss-20b': 'gpt-oss-20b', 'Qwen/Qwen3.8-27B': 'Qwen 3.8 27B',
  })) assert.equal(resolveLocalModel(id).canonicalName, name);
  assert.equal(resolveLocalModel('someone/gemma-4-31B-it').status, 'unknown'); // 이름이 같은 남의 저장소는 그 저장소를 읽는다
});

test('GGUF 저장소: 본체 파일만 단계별로 모으고, 나뉜 파일은 다 있을 때만 더한다', () => {
  const qwen = buildsOf('unsloth/Qwen3.8-27B-GGUF');
  assert.deepEqual([qwen.kind, qwen.baseId], ['gguf', 'Qwen/Qwen3.8-27B']);
  assert.equal(qwen.files['UD-Q4_K_M'].bytes, 16_564_259_744);
  assert.equal(qwen.files.BF16.bytes, 49_986_159_616 + 4_671_576_000); // 두 조각의 합, mmproj-BF16이 아니다
  assert.deepEqual(qwen.files.Q4_0.names, ['Qwen3.8-27B-Q4_0.gguf']); // mtp-…-Q4_0(초안 모델)이 아니다
  assert.ok(buildsOf('mradermacher/Qwen3.8-27B-i1-GGUF').files.Q4_K_M.bytes > 15e9); // '….i1-Q4_K_M.gguf'
  const oss = buildsOf('ggml-org/gpt-oss-120b-GGUF').files; // eagle3-…(초안 모델) 제외
  assert.deepEqual(Object.keys(oss), ['MXFP4']);
  assert.equal(oss.MXFP4.bytes, 63_387_346_208);
  const llama = buildsOf('bartowski/Meta-Llama-3.1-8B-Instruct-GGUF');
  assert.equal(llama.baseId, 'meta-llama/Llama-3.1-8B-Instruct');
  assert.equal(llama.files.Q4_K_M.bytes, 4_920_739_232);
  assert.ok(llama.files.F32.bytes > llama.files.Q8_0.bytes); // 소문자 'f32'
  // 보조 파일(LoRA)이 섞인 저장소, 단계 앞에 배포자 꼬리표(AD-)가 붙은 저장소
  assert.equal('F16' in buildsOf('SC117/Qwen4-35B-A3B-abliterated-UD-GGUF').files, false);
  assert.equal(buildsOf('AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF').files.IQ2_XS.bytes, 12_709_689_632 + 11_520_258_240);
  // 조각 하나가 빠지면 그 단계는 없는 것이다 — 반쪽 크기로 "들어간다"고 하지 않는다
  const siblings = repos['unsloth/Qwen3.8-27B-GGUF'].siblings.filter((s) => !s.rfilename.endsWith('BF16-00002-of-00002.gguf'));
  assert.equal('BF16' in buildsOf('unsloth/Qwen3.8-27B-GGUF', { siblings }).files, false);
  assert.equal(hfBuilds(repos['zai-org/GLM-5.4']), null); // 양자화 저장소가 아니다
});

test('MLX·FP8 저장소: 저장소 전체가 한 단계이고 무게는 safetensors 바이트의 합이다', () => {
  const mlx = buildsOf('mlx-community/Qwen3.8-27B-4bit');
  assert.deepEqual([mlx.kind, mlx.baseId, Object.keys(mlx.files)], ['mlx', 'Qwen/Qwen3.8-27B', ['4-bit']]);
  assert.equal(mlx.files['4-bit'].bytes, 16_054_541_349);
  assert.deepEqual(Object.keys(buildsOf('mlx-community/gpt-oss-20b-MXFP4-Q8').files), ['MXFP4-Q8']);
  const fp8 = buildsOf('Qwen/Qwen3.8-27B-FP8');
  assert.deepEqual([fp8.kind, Object.keys(fp8.files), fp8.files.FP8.bytes], ['safetensors', ['FP8'], 30_866_866_928]);
});

test('파일 고르기: UD- 판만 있으면 그것을, 하나뿐이면 그것을 쓰고, 없는 단계는 고르지 않는다', () => {
  const { files } = buildsOf('unsloth/Qwen3.8-27B-GGUF');
  const cases = { Q4_K_M: 'UD-Q4_K_M', q8_0: 'Q8_0', 'UD-Q4_K_XL': 'UD-Q4_K_XL', Q4_K_XL: 'UD-Q4_K_XL', FP16: 'BF16', Q3_K_M: null };
  for (const [want, got] of Object.entries(cases)) assert.equal(pickHfBuild(files, want), got, want);
  assert.equal(pickHfBuild(files), 'UD-Q4_K_M'); // 아무 말 없으면 Q4_K_M (Ollama·llama.cpp -hf와 같은 기본값)
  assert.equal(pickHfBuild(buildsOf('unsloth/Muse-Glimmer-1.5-30B-GGUF').files), 'UD-Q4_K_XL'); // Q4_K_M이 없으면 가장 가까운 4비트 — BF16(52 GiB)이 아니다
  const one = buildsOf('ggml-org/gpt-oss-120b-GGUF').files;
  assert.equal(pickHfBuild(one), 'MXFP4');
  assert.equal(pickHfBuild(one, 'Q4_K_M'), null);
  const mlx = buildsOf('mlx-community/Qwen3.8-27B-4bit').files;
  for (const want of [undefined, '4', '4bit', '4-bit']) assert.equal(pickHfBuild(mlx, want), '4-bit');
  assert.equal(pickHfBuild(mlx, '8'), null);
});

test('GGUF 저장소 모델: 구조는 목록의 원본 모델, 무게는 고른 파일의 크기 그대로다', () => {
  // 마지막 칸 = 카드 밖(시스템 메모리)에 남는 입력 단어표. 목록이 머리글을 읽어 둔 파일은 그 값 그대로, 처음 보는 파일은 그 단계의 가장 작은 형식(4.25비트),
  // 출력층과 묶인 모델(Gemma)은 0이다 — input-table.test.mjs
  for (const [id, tier, catalog, bytes, table] of [
    ['unsloth/Qwen3.8-27B-GGUF', 'Q4_K_M', 'Qwen 3.8 27B', 16_564_259_744, 715_161_600],
    ['unsloth/Qwen3.8-27B-GGUF', 'UD-Q4_K_XL', 'Qwen 3.8 27B', 17_659_407_264, 248_320 * 5120 * 4.25 / 8],
    ['unsloth/gpt-oss-20b-GGUF', 'Q4_K_M', 'gpt-oss-20b', 11_624_759_488, 201_088 * 2880 * 4.25 / 8],
    ['bartowski/google_gemma-4-31B-it-GGUF', 'Q4_K_M', 'Gemma 4 31b', 19_598_489_952, 0],
    ['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 'Q4_K_M', 'Llama-3.1-8B-Instruct', 4_920_739_232, 295_501_824],
    ['ggml-org/gpt-oss-120b-GGUF', undefined, 'gpt-oss-120b', 63_387_346_208, 615_329_280],
  ]) {
    const model = repoModel(id);
    assert.equal(model.name, id.split('/')[1]);
    const { weightBpw } = hfBuildFor(model, tier, card('RTX 4090'));
    const s = simulate(model, card('RTX 4090'), 8192, { weightBpw, kvBits: 16 });
    const ref = simulate(row(catalog), card('RTX 4090'), 8192, { weightBpw: 4.8944, kvBits: 16 });
    close(s.param, (bytes - table) / GIB);
    close(s.kv, ref.kv); // 구조는 그대로
    // 이름으로 물었을 때 세는 바로 그 파일이면 답도 같다
    if (row(catalog).ggufFiles.Q4_K_M.counted[1] === bytes) close(s.used, ref.used);
    close(s.rtDyn, ref.rtDyn);
    close(s.linearState, ref.linearState);
  }
  // 단계 이름만으로 물어도(웹의 단계 선택) 그 저장소의 파일 크기를 쓴다: 맥은 16,564,259,744 B = 15.43 GiB 전체, 카드는 표 0.67을 뺀 14.76
  assert.equal(calcParamMemory(repoModel('unsloth/Qwen3.8-27B-GGUF'), 4.8944, 64).totalGB.toFixed(2), '15.43');
  assert.equal(calcParamMemory(repoModel('unsloth/Qwen3.8-27B-GGUF'), 4.8944, card('RTX 4090')).totalGB.toFixed(2), '14.76');
  // 판정과 최대 문맥이 같은 무게를 쓴다
  const model = repoModel('unsloth/Qwen3.8-27B-GGUF');
  const { weightBpw } = hfBuildFor(model, 'UD-Q6_K_XL', card('RTX 4090'));
  const most = calcMaxContext(model, card('RTX 4090'), { weightBpw, kvBits: 16 });
  if (most) assert.notEqual(simulate(model, card('RTX 4090'), most, { weightBpw, kvBits: 16 }).verdict, 'no');
});

test('MLX 저장소 모델: 맥에서 파일 크기 그대로 세고, 이미 담긴 스케일·바이어스를 또 얹지 않는다', () => {
  const model = repoModel('mlx-community/Qwen3.8-27B-4bit');
  const { tier, weightBpw } = hfBuildFor(model, undefined, 64);
  assert.equal(tier, '4-bit');
  const s = simulate(model, 64, 8192, { weightBpw, kvBits: 16 });
  close(s.param, 16_054_541_349 / GIB); // 14.95 GiB
  // 저장소 이름만 바뀐 같은 구조(카탈로그 행)와 가중치 밖의 몫이 같다 — 파일에 든 스케일을 또 세지 않는다
  assert.equal(calcRuntimeOverhead(model, 8192, s.quant, s.device).paramOverheadGB, 0);
  close(s.rtDyn, simulate(row('Qwen 3.8 27B'), 64, 8192, { weightBpw: 4, kvBits: 16 }).rtDyn - row('Qwen 3.8 27B').totalParams * 1e9 / 16 / GIB);
  const most = calcMaxContext(model, 24, { weightBpw, kvBits: 16 });
  assert.notEqual(simulate(model, 24, Math.max(1, most), { weightBpw, kvBits: 16 }).verdict, most ? 'no' : 'yes');
  // 파서가 모르던 Gemma 4·Qwen4·gpt-oss의 MLX 저장소도 원본 구조로 답한다
  for (const [id, bytes] of [['mlx-community/gemma-4-31b-it-4bit', 18_412_016_676], ['mlx-community/Qwen4-35B-A3B-4bit', 32_154_957_785], ['mlx-community/gpt-oss-20b-MXFP4-Q8', 12_076_207_568]]) {
    const m = repoModel(id);
    close(simulate(m, 128, 8192, { weightBpw: hfBuildFor(m, undefined, 128).weightBpw, kvBits: 16 }).param, bytes / GIB);
  }
  // GGUF도 맥에서 돈다(Ollama·LM Studio) — 같은 규칙
  const gguf = repoModel('unsloth/Qwen3.8-27B-GGUF');
  close(simulate(gguf, 64, 8192, { weightBpw: hfBuildFor(gguf, 'Q8_0', 64).weightBpw, kvBits: 16 }).param, buildsOf('unsloth/Qwen3.8-27B-GGUF').files.Q8_0.bytes / GIB);
});

test('저장소 모델: 원본을 모르거나, 원본과 크기·모양이 어긋나거나, 그 장비용이 아니면 계산하지 않는다', () => {
  const G = 'unsloth/Qwen3.8-27B-GGUF';
  assert.throws(() => repoModel(G, { tags: [] }), code('no_base_model'));
  assert.throws(() => repoModel(G, { tags: ['base_model:quantized:a/b', 'base_model:quantized:c/d'] }), code('no_base_model'));
  assert.throws(() => repoModel(G, { tags: ['base_model:quantized:a/b'] }), code('base_model_unread')); // 목록에 없는데 읽어 오지도 않았다
  // 가지치기한 모델을 원본 이름으로 올린 저장소: 파라미터 수가 40% 적다
  assert.throws(() => repoModel(G, { gguf: { total: 16_400_000_000 } }), code('base_mismatch'));
  // 파라미터 수를 엉뚱한 파일(LoRA·초안 모델)에서 읽은 저장소는 파일 크기로 확인한다 — 다운로드 2·3위 Qwen4 저장소가 그렇다
  assert.equal(repos['AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF'].gguf.total, 26_817_024);
  assert.equal(repoModel('AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF').layerCount, row('Qwen4-35B-A3B').layerCount);
  const half = repos[G].siblings.map((s) => ({ ...s, size: Math.round(s.size / 2) }));
  assert.throws(() => repoModel(G, { gguf: { total: 1000 }, siblings: half }), code('base_mismatch'));
  // MLX 저장소는 config가 있으므로 층 수·폭을 직접 맞춰 본다
  const m = 'mlx-community/Qwen3.8-27B-4bit';
  const other = { ...repos[m].config, text_config: { ...repos[m].config.text_config, num_hidden_layers: 48 } };
  assert.throws(() => modelFromHfRepo({ id: m, builds: hfBuilds(repos[m], other) }), code('base_mismatch'));
  // 실행기가 다른 장비
  assert.throws(() => hfBuildFor(repoModel(m), undefined, card('RTX 4090')), code('mac_only'));
  assert.throws(() => hfBuildFor(repoModel('Qwen/Qwen3.8-27B-FP8'), undefined, 64), code('card_only'));
  assert.throws(() => hfBuildFor(repoModel(G), 'Q3_K_M', card('RTX 4090')), (e) => e.code === 'no_such_file' && /UD-Q4_K_M/.test(e.message));
});

test('FP8·NVFP4 저장소: 그래픽카드에서 파일 크기 그대로 세고, 다른 실행기라는 전제를 단다', () => {
  const model = repoModel('Qwen/Qwen3.8-27B-FP8');
  const { tier, weightBpw } = hfBuildFor(model, undefined, card('RTX 5090'));
  const s = simulate(model, card('RTX 5090'), 8192, { weightBpw, kvBits: 16 });
  assert.equal(tier, 'FP8');
  close(s.param, 30_866_866_928 / GIB); // 28.75 GiB — 2.25.0은 Q4_K_M 크기로 답했다
  assert.ok(s.structuralAssumptions.some((a) => a.id === 'safetensors-build-runtime'));
});

test('표를 카드 밖에 두는 모델(Qwen4 · Gemma 4 e2b): 파일에서 표의 몫을 정확히 뺀다', () => {
  const id = 'unsloth/Qwen4-35B-A3B-GGUF';
  const model = repoModel(id);
  const gpu = card('RTX 4090');
  assert.equal(hostTableTensor(model, gpu), 'per_layer_token_embd.weight');
  assert.equal(hostTableTensor(model, 64), null); // 통합 메모리에는 '카드 밖'이 없다
  assert.equal(hostTableTensor(repoModel('unsloth/Qwen3.8-27B-GGUF'), gpu), null);
  // 표의 크기를 읽지 않은 파일은 고르지 않는다. 목록이 머리글을 읽어 둔 파일(이 저장소의 Q4_K_M)은 두 표를 다 안다: 35,184,587,040 − 11,520,258,048 − 349,634,560
  assert.throws(() => hfBuildFor(model, 'UD-Q4_K_XL', gpu), code('table_size_unknown'));
  close(calcParamMemory(model, 4.8944, gpu).totalGB, 23_314_694_432 / GIB);
  // 표를 읽으면 파일 − 낱말 표: 25,096,552,544 + 11,520,258,240 − 11,520,258,048. 카드 한 장에서는 입력 단어표(248,320 × 2,048 × 4.25비트)도 뺀다
  model.builds.files['UD-Q4_K_XL'].tableBytes = 11_520_258_048;
  const xl = hfBuildFor(model, 'UD-Q4_K_XL', gpu);
  const s = simulate(model, gpu, 8192, { weightBpw: xl.weightBpw, kvBits: 16 });
  close(s.param, (25_096_552_736 - 270_172_160) / GIB);
  close(s.pleOffloadGB, 11_520_258_048 / GIB);
  // 여러 장이면 입력 단어표까지 세고, 통합 메모리에서는 파일 전체를 센다
  const two = combineGpus([GPUS.find((g) => g.name === 'RTX 4090'), GPUS.find((g) => g.name === 'RTX 4090')]);
  close(simulate(model, two, 8192, { weightBpw: xl.weightBpw, kvBits: 16 }).param, 25_096_552_736 / GIB);
  close(simulate(model, 128, 8192, { weightBpw: hfBuildFor(model, 'UD-Q4_K_XL', 128).weightBpw, kvBits: 16 }).param, (25_096_552_544 + 11_520_258_240) / GIB);
});

test('GGUF 머리글에서 텐서 하나의 크기를 읽는다', () => {
  const entry = (name, dims, type) => {
    const head = Buffer.alloc(8); head.writeBigUInt64LE(BigInt(name.length));
    const tail = Buffer.alloc(4 + dims.length * 8 + 4 + 8);
    tail.writeUInt32LE(dims.length, 0); dims.forEach((d, i) => tail.writeBigUInt64LE(BigInt(d), 4 + i * 8)); tail.writeUInt32LE(type, 4 + dims.length * 8);
    return Buffer.concat([head, Buffer.from(name), tail]);
  };
  const T = 'per_layer_token_embd.weight';
  const wrap = (e) => Buffer.concat([Buffer.from('xx noise per_layer_token_embd is mentioned here'), e, Buffer.alloc(50)]);
  assert.equal(ggufTensorBytes(wrap(entry(T, [128, 160_003_584], 20)), T), 11_520_258_048); // IQ4_NL 4.5비트
  assert.equal(ggufTensorBytes(wrap(entry(T, [8960, 262_144], 13)), T), 1_614_807_040); // Q5_K 5.5비트
  assert.equal(ggufTensorBytes(wrap(entry(T, [128, 160_003_584], 8)), T), 21_760_487_424); // Q8_0
  assert.equal(ggufTensorBytes(wrap(entry(T, [128, 160_003_584], 99)), T), null); // 모르는 형식
  assert.equal(ggufTensorBytes(Buffer.from('nothing here'), T), null);
  assert.equal(ggufTensorBytes(wrap(entry(T, [128, 160_003_584], 20)).subarray(0, 90), T), null); // 중간에서 끊긴 조각
});

test('제안: 저장소 링크에는 그 저장소에 있는 더 작은 파일만 권한다', () => {
  const model = repoModel('unsloth/Qwen3.8-27B-GGUF');
  const gpu = card('RTX 4060 Ti 16GB');
  const q8 = hfBuildFor(model, 'Q8_0', gpu);
  assert.equal(simulate(model, gpu, 8192, { weightBpw: q8.weightBpw, kvBits: 16 }).verdict, 'no');
  const fix = suggestFixGpu(model, gpu, 8192, { weightBpw: q8.weightBpw, kvBits: 16 }, (ko, en) => en);
  assert.equal(fix.kind, 'gguf');
  assert.ok(fix.tier in model.builds.files, fix.tier);
  assert.match(fix.text, new RegExp(`${fix.tier} file in the same repository`));
  assert.notEqual(simulate(model, gpu, 8192, { weightBpw: hfBuildFor(model, fix.tier, gpu).weightBpw, kvBits: 16 }).verdict, 'no');
  // 그보다 한 단계 큰 파일은 안 들어간다(가장 큰 것부터 권한다)
  const bytes = (t) => model.builds.files[t].bytes;
  const next = Object.keys(model.builds.files).filter((t) => bytes(t) > bytes(fix.tier)).sort((a, b) => bytes(a) - bytes(b))[0];
  assert.equal(simulate(model, gpu, 8192, { weightBpw: hfBuildFor(model, next, gpu).weightBpw, kvBits: 16 }).verdict, 'no');
  const mac = suggestFix(model, 24, 8192, { weightBpw: hfBuildFor(model, 'Q8_0', 24).weightBpw, kvBits: 16 }, (ko, en) => en);
  assert.ok(mac.kind !== 'gguf' || mac.tier in model.builds.files);
  assert.notEqual(mac.kind, 'bits'); // "4비트로 양자화하면"은 저장소 링크의 답이 아니다
});

test('입력 읽기: 내려받은 파일 이름과 Ollama 꼬리표에서도 모델과 단계를 나눈다', () => {
  for (const [input, name, tier] of [
    ['Qwen3.8-27B-Q4_K_M.gguf', 'Qwen 3.8 27B', 'Q4_K_M'],
    ['~/models/gemma-4-31B-it-Q6_K.gguf', 'Gemma 4 31b', 'Q6_K'],
    ['llama3.1:8b-instruct-q4_K_M', 'Llama-3.1-8B-Instruct', 'Q4_K_M'],
    ['ollama run qwen3.8:27b-q8_0', 'Qwen 3.8 27B', 'Q8_0'],
    ['gemma4:31b-it-bf16', 'Gemma 4 31b', 'FP16'],
    ['gpt-oss:20b', 'gpt-oss-20b', null],
    ['Qwen 3.8 27B', 'Qwen 3.8 27B', null],
    ['Qwen/Qwen3.8-27B:Q5_K_M', 'Qwen 3.8 27B', 'Q5_K_M'],
  ]) {
    const got = readModelInput(input);
    assert.deepEqual([resolveLocalModel(got.name).canonicalName, got.tier], [name, tier], input);
  }
  // 우리 단계표에 없는 형식은 이름에서 떼지 않는다 — 다른 크기로 답하지 않고 후보를 보여 준다
  assert.deepEqual(readModelInput('Qwen3.8-27B-FP8'), { name: 'Qwen3.8-27B-FP8', tier: null, ref: null });
  assert.equal(resolveLocalModel('Qwen3.8-27B-FP8').status, 'unknown');
});

test('Gemma 4 개조판: 공식 구성과 구조 값이 전부 같으면 그 모델의 구조로 계산하고, 하나라도 다르면 거절한다', () => {
  const total = 31_273_088_876;
  const evidence = { revision: 'a'.repeat(40), safetensorsParameters: { BF16: total }, safetensorsTotal: total };
  const tuned = parseHfConfig('TheDrummer/Artemis-31B-v1.2', artemis.config, total * 2, evidence);
  const base = row('Gemma 4 31b');
  assert.deepEqual([tuned.name, tuned.custom, tuned.sourceId], ['Artemis-31B-v1.2', true, 'TheDrummer/Artemis-31B-v1.2']);
  for (const ctx of [512, 8192, 262_144]) {
    const [a, b] = [tuned, base].map((m) => simulate(m, card('RTX 5090'), ctx, { weightBpw: 4.8944, kvBits: 16 }));
    for (const k of ['param', 'kv', 'rtDyn', 'used']) close(a[k], b[k]);
  }
  const text = artemis.config.text_config;
  for (const patch of [{ num_global_key_value_heads: 8 }, { sliding_window: 4096 }, { attention_k_eq_v: false }, { global_head_dim: 256 }, { num_hidden_layers: 48 },
    { layer_types: text.layer_types.map(() => 'full_attention') }, { some_new_attention_layers: 3 }]) {
    assert.throws(() => parseHfConfig('x/y', { ...artemis.config, text_config: { ...text, ...patch } }, total * 2, evidence), JSON.stringify(patch).slice(0, 60));
  }
  // 공식 구성 다섯 개가 각각 자기 행으로 간다(표에 옮겨 적은 값의 확인)
  for (const [id, { row: name, config }] of Object.entries(gemma4)) {
    const n = row(name).totalParams * 1e9;
    const m = parseHfConfig(`tuner/${id.split('/')[1]}-tuned`, config, n * 2, { ...evidence, safetensorsParameters: { BF16: n }, safetensorsTotal: n });
    assert.deepEqual([m.quantAdjustRow, m.layerCount, m.slidingWindow, m.globalAttnLayers, m.pleParams], [name, row(name).layerCount, row(name).slidingWindow, row(name).globalAttnLayers, row(name).pleParams], id);
  }
  // 층을 덜어 낸 개조판은 구성이 같다고 적혀 있어도 파라미터 수가 다르다
  assert.throws(() => parseHfConfig('x/y', artemis.config, total, { ...evidence, safetensorsParameters: { BF16: total / 2 }, safetensorsTotal: total / 2 }), code('base_mismatch'));
});

test('이름만 구조처럼 생긴 값(토큰 번호 · 그림 층 번호)은 거절 이유가 아니다 — Mistral Small · Devstral · Gemma 3', () => {
  const parse = (id, patch = {}, text = {}) => {
    const n = 24e9;
    const c = popular[id];
    return parseHfConfig(id, { ...c, ...patch, text_config: { ...c.text_config, ...text } }, n * 2, { revision: 'a'.repeat(40), safetensorsParameters: { BF16: n }, safetensorsTotal: n });
  };
  const small = parse('mistralai/Mistral-Small-3.2-24B-Instruct-2506');
  assert.deepEqual([small.layerCount, small.kvHeads, small.kvHeadDim, small.slidingWindow || 0], [40, 8, 128, 0]);
  assert.equal(calcKVCache(small, 8192, 16).totalBytes, 40 * 2 * 8 * 128 * 2 * 8192); // 손계산: 층 40 × (K+V) × 헤드 8 × 128차원 × 2 B
  assert.equal(parse('mistralai/Devstral-Small-2-24B-Instruct-2512').maxContext, 393_216);

  // Gemma 3: 층 배치를 숫자 하나로 적는다. 여섯 층마다 전역 층 하나 — transformers configuration_gemma3.py(ecff27cf) · llama.cpp gemma3.cpp load_swa_pattern(ml, 6)(43f93ee8)
  const g27 = parse('unsloth/gemma-3-27b-it');
  assert.deepEqual([g27.layerCount, g27.globalAttnLayers, g27.slidingAttnLayers ?? g27.layerCount - g27.globalAttnLayers, g27.slidingWindow], [62, 10, 52, 1024]);
  assert.equal(calcKVCache(g27, 8192, 16).totalBytes, (10 * 8192 + 52 * 1024) * 2 * 16 * 128 * 2);
  const g12 = parse('unsloth/gemma-3-12b-it');
  assert.deepEqual([g12.layerCount, g12.globalAttnLayers, g12.slidingWindow], [48, 8, 1024]);
  // 같은 배치를 목록으로 적어도 같은 답, 숫자가 다르면 다른 배치
  const listed = Array.from({ length: 62 }, (_, i) => ((i + 1) % 6 ? 'sliding_attention' : 'full_attention'));
  assert.deepEqual(calcKVCache(parse('unsloth/gemma-3-27b-it', {}, { layer_types: listed }), 8192, 16), calcKVCache(g27, 8192, 16));
  assert.equal(parse('unsloth/gemma-3-27b-it', {}, { sliding_window_pattern: 2 }).globalAttnLayers, 31);

  // 값이 다른 뜻이 되면 여전히 거절한다
  for (const [patch, text] of [[{ image_token_index: 'topk' }], [{ vision_feature_layer: { a: 1 } }], [{}, { attn_logit_softcapping: 50 }], [{}, { sliding_window_pattern: 'LLG' }],
    [{}, { sliding_window_pattern: 0 }], [{}, { use_bidirectional_attention: true }], [{}, { index_topk: 5 }]]) {
    assert.throws(() => parse('unsloth/gemma-3-27b-it', patch, text), JSON.stringify([patch, text]));
  }
});

const json = (value, status = 200) => new Response(JSON.stringify(value), { status, headers: { 'content-type': 'application/json' } });
const listing = (url) => decodeURIComponent(new URL(url).pathname).match(/^\/api\/models\/([^/]+\/[^/]+)$/)?.[1];
// 고정한 목록만 답하는 가짜 HF — 부른 주소를 모두 남긴다
const fakeHf = (extra = {}) => {
  const seen = [];
  const all = { ...repos, ...extra };
  return { seen, fetchImpl: async (url) => {
    seen.push(String(url));
    const id = listing(url);
    if (id) return all[id] ? json(all[id]) : json({ error: 'nope' }, 401);
    const file = decodeURIComponent(new URL(url).pathname).match(/^\/([^/]+\/[^/]+)\/resolve\/([a-f0-9]{40})\/(.+)$/);
    const repo = file && all[file[1]];
    if (repo?.sha === file?.[2] && file[3] === 'config.json' && repo.config) return json(repo.config);
    return new Response('', { status: 404 });
  } };
};

test('가져오기: 원본이 목록에 있으면 저장소 목록과 파일 맨 앞만 읽는다 (MLX는 목록과 config)', async () => {
  const hf = fakeHf();
  const remote = await fetchHfModel('hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M', hf);
  assert.equal(hf.seen.length, 2); // 목록 + 고른 파일의 첫 64 KiB
  assert.deepEqual([remote.id, remote.tier, remote.revision], ['unsloth/Qwen3.8-27B-GGUF', 'Q4_K_M', repos['unsloth/Qwen3.8-27B-GGUF'].sha]);
  assert.equal(modelFromHfRepo(remote).builds.baseId, 'Qwen/Qwen3.8-27B');
  const mac = fakeHf();
  const mlx = modelFromHfRepo(await fetchHfModel('mlx-community/Qwen3.8-27B-4bit', mac));
  assert.equal(mac.seen.length, 2);
  assert.deepEqual([mlx.builds.kind, mlx.layerCount], ['mlx', row('Qwen 3.8 27B').layerCount]);
});

test('가져오기: 원본이 또 다른 GGUF 저장소면 그 원본까지 따라간다', async () => {
  const hf = fakeHf();
  const model = modelFromHfRepo(await fetchHfModel('SC117/Qwen4-35B-A3B-abliterated-UD-GGUF', hf));
  assert.deepEqual([model.builds.baseId, model.layerCount, hf.seen.length], ['Qwen/Qwen4-35B-A3B', row('Qwen4-35B-A3B').layerCount, 3]); // 두 저장소의 목록 + 파일 맨 앞
  // 서로를 원본이라고 적은 저장소에서 멈춘다
  const sha = 'b'.repeat(40);
  const loop = { siblings: [{ rfilename: 'A-Q4_K_M.gguf', size: 5e9 }], sha };
  await assert.rejects(fetchHfModel('x/A-GGUF', fakeHf({ 'x/A-GGUF': { ...loop, tags: ['base_model:quantized:y/A-GGUF'] }, 'y/A-GGUF': { ...loop, tags: ['base_model:quantized:x/A-GGUF'] } })), code('no_base_model'));
});

test('가져오기: 목록에 없는 원본은 그 모델의 config를 같은 방식으로 읽는다', async () => {
  const sha = 'a'.repeat(40);
  const config = { model_type: 'llama', architectures: ['LlamaForCausalLM'], hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8, vocab_size: 128256, intermediate_size: 14336, max_position_embeddings: 131072, torch_dtype: 'bfloat16', tie_word_embeddings: false, rms_norm_eps: 1e-5, rope_theta: 500000 };
  const hf = fakeHf({
    'x/Tuned-8B-GGUF': { ...structuredClone(repos['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF']), tags: ['base_model:quantized:someone/Tuned-8B'],
      siblings: repos['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF'].siblings.map((s) => ({ ...s, rfilename: s.rfilename.replace('Meta-Llama-3.1-8B-Instruct', 'Tuned-8B') })) },
    'someone/Tuned-8B': { sha, config, safetensors: { parameters: { BF16: 8_030_261_312 }, total: 8_030_261_312 }, siblings: [{ rfilename: 'model.safetensors', size: 16_060_556_376 }] },
  });
  const model = modelFromHfRepo(await fetchHfModel('x/Tuned-8B-GGUF', hf));
  assert.deepEqual([model.name, model.layerCount, model.kvHeads, model.builds.baseId], ['Tuned-8B-GGUF', 32, 8, 'someone/Tuned-8B']);
  close(calcParamMemory(model, 4.8944, card('RTX 4090')).totalGB, (4_920_739_232 - 128_256 * 4096 * 4.25 / 8) / GIB); // 공식 config가 출력층을 따로 둔다 → 입력 단어표는 카드 밖
});

// 3진수처럼 새로 나온 압축 판은 파일 이름에 단계가 없다 — 2026-12-31 인기 목록 상위 두 저장소가 "그 파일은 모델이 아니다"로 거절됐다.
test('단계 이름이 없는 파일: 본체가 그것 하나거나 콕 집은 링크면 그 파일로 답하고, 파라미터 수로 원본과 견준다', async () => {
  const id = 'LoyalAI/loyal-6gb'; // Qwen3.8-27B의 3진수 판 · 6,161,190,240 B · 268억 9,599만 8,464개(비전·MTP를 뺀 본체)
  const bytes = repos[id].siblings[0].size;
  for (const input of [id, `https://huggingface.co/${id}/blob/main/loyal-6gb.gguf`]) {
    const model = modelFromHfRepo(await fetchHfModel(input, fakeHf()));
    assert.deepEqual([model.builds.baseId, Object.keys(model.builds.files)], ['Qwen/Qwen3.8-27B', ['loyal-6gb']], input);
    const build = hfBuildFor(model, null, card('RTX 3060 12GB'));
    assert.deepEqual([build.tier, build.bytes], ['loyal-6gb', bytes]);
    const s = simulate(model, card('RTX 3060 12GB'), 8192, { weightBpw: build.weightBpw, kvBits: 16 });
    close(s.param, bytes / GIB);
    assert.equal(s.kv, simulate(row('Qwen 3.8 27B'), card('RTX 3060 12GB'), 8192, { weightBpw: 4.8944, kvBits: 16 }).kv); // 구조는 원본 그대로다
    assert.throws(() => hfBuildFor(model, 'Q4_K_M', card('RTX 4090')), /no Q4_K_M file in LoyalAI\/loyal-6gb — it has: loyal-6gb/);
  }
  const lone = (patch) => modelFromHfRepo({ id, builds: buildsOf(id, patch) });
  const file = (rfilename, size) => ({ rfilename, size });
  // 몇 비트인지 이름이 말해 주지 않으므로 파라미터 수가 유일한 근거다
  assert.throws(() => lone({ gguf: { total: 14e9 } }), code('base_mismatch')); // 절반만 남긴 판
  assert.throws(() => lone({ gguf: undefined }), code('base_mismatch'));
  assert.throws(() => lone({ siblings: [file('loyal-6gb.gguf', 90e9)] }), code('base_mismatch')); // 16비트보다 크다
  // 이름 없는 파일이 둘이면 고르지 않는다. 콕 집으면 그것이다. 단계 이름이 있는 파일이 있으면 그쪽이 본체다.
  const two = { siblings: [file('loyal-6gb.gguf', bytes), file('loyal-7gb.gguf', 7.4e9)] };
  assert.throws(() => lone(two), code('no_main_file'));
  const picked = modelFromHfRepo(await fetchHfModel(`https://huggingface.co/${id}/resolve/main/loyal-7gb.gguf`, fakeHf({ [id]: { ...repos[id], ...two } })));
  assert.deepEqual(Object.values(picked.builds.files).map((f) => f.bytes), [7.4e9]);
  assert.deepEqual(Object.keys(lone({ siblings: [file('loyal-6gb.gguf', bytes), file('Loyal-Q4_K_M.gguf', 16.5e9)] }).builds.files), ['Q4_K_M']);
  // 보조 파일은 하나뿐이어도 본체가 아니다
  assert.throws(() => lone({ siblings: [file('mmproj-loyal.gguf', 9e8)] }), code('no_main_file'));
  await assert.rejects(fetchHfModel(`https://huggingface.co/${id}/blob/main/mmproj-loyal.gguf`, fakeHf({ [id]: { ...repos[id], siblings: [...repos[id].siblings, file('mmproj-loyal.gguf', 9e8)] } })), code('not_main_file'));
});

test("비트 수를 '3.1bpw'처럼 적은 파일도 단계다", async () => {
  const id = 'oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF';
  const model = modelFromHfRepo(await fetchHfModel(id, fakeHf()));
  const size = (name) => repos[id].siblings.find((f) => f.rfilename.endsWith(name)).size;
  assert.deepEqual(Object.fromEntries(Object.entries(model.builds.files).map(([t, f]) => [t, f.bytes])), { '3.1BPW': size('3.1bpw.gguf'), '2.5BPW': size('2.5bpw.gguf') });
  assert.equal(pickHfBuild(model.builds.files, null), '3.1BPW'); // 4비트에 가까운 쪽
  assert.equal(hfBuildFor(model, '2.5bpw', card('RTX 3080 10GB')).bytes, size('2.5bpw.gguf'));
  assert.equal(parseHfRef(`https://huggingface.co/${id}/blob/main/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf`).tier, '2.5BPW');
});

test('가져오기: 원본이 크기를 읽을 수 없는 개조판이면 그 개조판의 원본까지 따라간다', async () => {
  const id = 'LoyalAI/Loyal-Puli-1.5-30B-GGUF'; // 원본 Loyal-Puli-1.5-30B는 .st 조각뿐이고, Muse-Glimmer-1.5-30B를 고친 것이라고 적혀 있다
  const model = modelFromHfRepo(await fetchHfModel(id, fakeHf()));
  assert.deepEqual([model.builds.baseId, model.layerCount], ['meta-models/Muse-Glimmer-1.5-30B', row('Muse-Glimmer-1.5-30B').layerCount]);
  assert.equal(hfBuildFor(model, 'TQ1_G', card('RTX 4060')).bytes, repos[id].siblings.find((f) => f.rfilename.includes('TQ1_G')).size);
  const base = 'LoyalAI/Loyal-Puli-1.5-30B';
  const without = (tags) => fakeHf({ [base]: { ...repos[base], tags } });
  await assert.rejects(fetchHfModel(id, without([])), code('base_model_unread')); // 원본을 적지 않은 개조판
  await assert.rejects(fetchHfModel(id, without(['base_model:finetune:meta-models/Muse-Glimmer-1.5-30B', 'base_model:finetune:Qwen/Qwen3.8-27B'])), code('base_model_unread')); // 둘을 섞은 판
  await assert.rejects(fetchHfModel(id, without([`base_model:finetune:${base}`])), code('no_base_model')); // 자기 자신
  const pruned = structuredClone(repos[base]); pruned.config.text_config.num_hidden_layers = 40; // 층을 덜어 낸 개조판
  await assert.rejects(async () => modelFromHfRepo(await fetchHfModel(id, fakeHf({ [base]: pruned }))), code('base_mismatch'));
});

test('가져오기: 원본을 적지 않은 저장소 — 같은 조직의 같은 이름, 어댑터 관계, 맥용이면 자기 config', async () => {
  const sha = 'c'.repeat(40);
  const config = { model_type: 'qwen3', architectures: ['Qwen3ForCausalLM'], hidden_size: 4096, num_hidden_layers: 36, num_attention_heads: 32, num_key_value_heads: 8, head_dim: 128, vocab_size: 151936, intermediate_size: 13312, max_position_embeddings: 262144, torch_dtype: 'bfloat16', tie_word_embeddings: false };
  const params = 9_197_093_888;
  const origin = { sha, config, safetensors: { parameters: { BF16: params }, total: params }, siblings: [{ rfilename: 'model.safetensors', size: params * 2 }] };
  // 공식 배포자가 태그 없이 올린 'X-GGUF' → 같은 조직의 'X'
  const own = modelFromHfRepo(await fetchHfModel('ornith-ai/Ornith-1.5-9B-GGUF', fakeHf({ 'ornith-ai/Ornith-1.5-9B': origin })));
  assert.deepEqual([own.builds.baseId, own.layerCount, own.builds.files.Q4_K_M.bytes > 5e9], ['ornith-ai/Ornith-1.5-9B', 36, true]);
  await assert.rejects(async () => modelFromHfRepo(await fetchHfModel('ornith-ai/Ornith-1.5-9B-GGUF', fakeHf())), code('no_base_model')); // 그런 저장소가 없으면 모르는 것이다
  // LoRA가 섞여 '어댑터'로 분류된 GGUF 저장소도 원본은 하나다
  assert.equal(buildsOf('AtomicChat/Inkling-2-Mini-Uncensored-GGUF').baseId, 'thinkingmachines/Inkling-2-Mini');
  // 저장소 이름과 파일 이름이 조금 다른 배포자
  const david = 'DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF';
  assert.ok(buildsOf(david).files.Q4_K_M.bytes > 15e9);
  // 맥용 저장소에 원본 표시가 없으면 자기 config가 구조다. 무게는 파일 크기(4,284,346,255 B의 safetensors), 비트 수는 4비트
  const id = 'mlx-community/Qwen2.5-Coder-7B-Instruct-4bit';
  const hf = fakeHf();
  const coder = modelFromHfRepo(await fetchHfModel(id, hf));
  assert.equal(hf.seen.length, 2);
  assert.deepEqual([coder.layerCount, coder.kvHeads, coder.builds.kind, Object.keys(coder.builds.files)], [28, 4, 'mlx', ['4-bit']]);
  close(simulate(coder, 16, 8192, { weightBpw: hfBuildFor(coder, undefined, 16).weightBpw, kvBits: 16 }).param, 4_284_346_255 / GIB);
  // 원본 저장소를 읽을 수 없는(승인 필요) 맥용 저장소도 자기 config로 답한다
  const gated = { ...structuredClone(repos[id]), tags: ['mlx', 'base_model:quantized:closed/Original'] };
  assert.equal(modelFromHfRepo(await fetchHfModel('x/Gated-4bit', fakeHf({ 'x/Gated-4bit': gated }))).layerCount, 28);
});

test('낱말 표를 따로 올린 저장소: 카드에는 첫 조각만 올라가고, 맥에서는 표까지 센다', async () => {
  // ISTA-DASLab(내려받기 840만): 단계마다 00001-of-00002만 있고 둘째 조각은 ngram/ 폴더의 표 하나를 같이 쓴다.
  const id = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF';
  const m = repoModel(id);
  const part = (name) => repos[id].siblings.find((s) => s.rfilename === name).size;
  const table = part('ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf'); // 표 두 개 중 작은 쪽 — 이것으로 돌아가면 돌아가는 것이다
  assert.deepEqual(Object.keys(m.builds.files).sort(), ['IQ2_S', 'IQ3_S', 'IQ3_XXS', 'Q2_K_XL', 'Q3_K', 'Q3_K_XL', 'Q3_K_XXS', 'Q4_K_S']);
  // 저장소 설명서의 "On GPU" 열(GB) + 호스트에 남는 토큰 임베딩 1.02 GB = 첫 조각 파일(0.5 GB 안쪽). 우리는 표의 크기를 모르므로 4비트 단계만
  // 가장 작은 형식(4.25비트 0.27 GB)을 빼고, 3비트 이하는 빼지 않는다 — 어느 쪽도 "On GPU"보다 작지 않다
  //   https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (README, 2026-12-31 확인)
  for (const [tier, onGpu] of [['IQ2_S', 11.88], ['Q2_K_XL', 12.96], ['IQ3_XXS', 14.03], ['IQ3_S', 15.11], ['Q3_K_XL', 17.27], ['Q4_K_S', 19.42]]) {
    const first = part(`Qwen4-35B-A3B-GSQ-RCO-${tier}-00001-of-00002.gguf`);
    const build = hfBuildFor(m, tier, card('RTX 5090'));
    const param = simulate(m, card('RTX 5090'), 8192, { weightBpw: build.weightBpw, kvBits: 16 }).param;
    close(param, (first - (tier === 'Q4_K_S' ? 270_172_160 : 0)) / GIB);
    assert.ok(param * GIB / 1e9 >= onGpu, tier);
    assert.ok(first / 1e9 >= onGpu + 1.02 && first / 1e9 <= onGpu + 1.02 + 0.5, `${tier}: ${first / 1e9}`);
    assert.equal(build.bytes, first + table);
  }
  // 크기를 이미 알면 네트워크로 다시 읽지 않는다
  assert.equal(await fetchTableBytes(m, 'IQ3_XXS', { fetchImpl: async () => { throw new Error('no network'); } }), table);
  // 조각은 다 있고 표만 따로인 저장소 — 표를 빼놓고 "맞는다"고 하지 않는다
  const deep = buildsOf('ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF');
  const engram = repos['ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF'].siblings.find((s) => /Engram/.test(s.rfilename)).size;
  assert.deepEqual(Object.keys(deep.files).sort(), ['IQ1_M', 'IQ1_S', 'IQ2_XXS']); // 표 파일은 모델 단계가 아니다
  assert.equal(deep.files.IQ1_M.tableBytes, engram);
  assert.ok(deep.files.IQ1_M.bytes - engram > 112 * GIB && deep.files.IQ1_M.bytes - engram < 113 * GIB);
});

test('여러 모델을 모아 둔 저장소: 파일을 콕 집은 링크면 그 파일로 답한다', async () => {
  const id = 'huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF';
  // 파일 이름의 낱말이 저장소 이름에 다 들어 있으면 그 저장소의 모델이다(폴더마다 완성된 파일이 있다 — 저장소 설명서의 실행 예)
  const whole = modelFromHfRepo(await fetchHfModel(id, fakeHf()));
  assert.equal(pickHfBuild(whole.builds.files), 'UD-Q4_K_M');
  assert.equal(Object.values(whole.builds.files).some((f) => f.names.some((n) => /patch/.test(n))), false);
  // 이름이 저장소와 다른 모델들뿐이면 고르지 않는다
  const mixed = { ...structuredClone(repos[id]), id: 'x/My-Collection-GGUF' };
  await assert.rejects(async () => modelFromHfRepo(await fetchHfModel('x/My-Collection-GGUF', fakeHf({ 'x/My-Collection-GGUF': mixed }))), code('no_main_file'));
  const file = 'unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
  const got = await fetchHfModel(`https://huggingface.co/${id}/blob/main/${file}`, fakeHf());
  assert.equal(got.tier, 'UD-Q4_K_M');
  const size = (n) => repos[id].siblings.find((s) => s.rfilename === file.replace('00001-of', `0000${n}-of`)).size;
  assert.equal(modelFromHfRepo(got).builds.files['UD-Q4_K_M'].bytes, size(1) + size(2));
  // 같은 단계가 다른 폴더에도 있으면 링크가 가리키는 쪽
  const swift = 'ukisai-Swift/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf';
  const other = modelFromHfRepo(await fetchHfModel(`https://huggingface.co/${id}/blob/main/${swift}`, fakeHf()));
  assert.ok(other.builds.files.IQ3_S.names.includes(swift));
});

test('HF가 적은 파라미터 수의 작은 흠: 1,536개 차이, 1비트의 묶음 수, 옛 config의 기본값', async () => {
  const read = async (id) => modelFromHfRepo(await fetchHfModel(id, fakeHf()));
  assert.equal((await read('ornith-ai/Ornith-1.5-9B-MLX')).totalParams, 9); // dtype별 합 8,953,803,264 · total 8,953,801,728 → 0.1B 자리 반올림
  // 1비트: U32 840,417,280개 × 4 B + F16 883,584,240개 × 2 B = 파일 크기 → 값은 U32 하나에 32개, 모두 27.78B
  const bonsai = await read('prism-ml/Bonsai-27B-mlx-1bit');
  assert.equal(bonsai.totalParams, 27.8);
  const vl = await read('mlx-community/Qwen3-VL-8B-Instruct-4bit'); // pruned_heads: {} · add_cross_attention: false …
  assert.deepEqual([vl.layerCount, vl.builds.files['4-bit'].bytes], [36, 5_353_972_197 + 406_693_049]);
  const far = structuredClone(repos['ornith-ai/Ornith-1.5-9B-MLX']);
  far.safetensors.total *= 0.99; // 1%가 다르면 다른 이야기다
  await assert.rejects(async () => modelFromHfRepo(await fetchHfModel('x/Far-MLX', fakeHf({ 'x/Far-MLX': far }))), /서로 달라요/);
});

test('가져오기: 색인 파일이 너무 크면 이름이 빠짐없는 조각 묶음의 합을 쓴다 (GLM-5.4 색인 13.2 MB)', async () => {
  const id = 'zai-org/GLM-5.4';
  const hf = fakeHf({ [id]: { ...repos[id], config: { model_type: 'x' } } });
  const remote = await fetchHfModel(id, hf);
  assert.equal(remote.totalSize, 780_238_652_828); // 282개 조각의 합
  assert.equal(hf.seen.some((u) => u.includes('index.json')), false);
  const siblings = repos[id].siblings.filter((s) => !s.rfilename.startsWith('model-00007-of-'));
  const partial = await fetchHfModel(id, fakeHf({ [id]: { ...repos[id], siblings, config: { model_type: 'x' } } }));
  assert.equal(partial.totalSize, null); // 조각이 하나라도 빠지면 합계를 만들지 않는다
});

test('표 크기 읽기: 조각의 앞부분만 읽고, 못 찾으면 null이다', async () => {
  const T = 'per_layer_token_embd.weight';
  const entry = Buffer.alloc(8 + T.length + 4 + 16 + 4 + 8);
  entry.writeBigUInt64LE(BigInt(T.length)); entry.write(T, 8); let p = 8 + T.length;
  entry.writeUInt32LE(2, p); entry.writeBigUInt64LE(128n, p + 4); entry.writeBigUInt64LE(160_003_584n, p + 12); entry.writeUInt32LE(20, p + 20);
  const model = repoModel('unsloth/Qwen4-35B-A3B-GGUF');
  const seen = [];
  const fetchImpl = async (url, { headers }) => {
    seen.push([decodeURIComponent(url.split('/').pop()), headers.Range]);
    return new Response(url.includes('00002-of-00002') ? entry : Buffer.alloc(64), { status: 206 });
  };
  const revision = repos['unsloth/Qwen4-35B-A3B-GGUF'].sha;
  assert.equal(await fetchTableBytes(model, 'UD-Q4_K_XL', { revision, fetchImpl }), 11_520_258_048);
  assert.ok(seen.every(([, range]) => { const [a, b] = range.slice(6).split('-').map(Number); return b - a < 1_000_000; }), JSON.stringify(seen)); // 작은 구간만
  assert.equal(await fetchTableBytes(model, 'UD-Q4_K_XL', { revision, fetchImpl: async () => new Response(Buffer.alloc(64), { status: 206 }) }), null);
  assert.equal(await fetchTableBytes(model, 'UD-Q4_K_XL', { revision, fetchImpl: async () => new Response('whole file', { status: 200 }) }), null); // 구간 요청을 무시하는 서버
});

test('CLI: 복사한 링크 그대로 답하고, 없는 단계는 있는 것을 알려 준다', () => {
  const stub = `data:text/javascript,${encodeURIComponent(`
    import { readFileSync } from 'node:fs';
    const { repos } = JSON.parse(readFileSync(${JSON.stringify(new URL('./fixtures/hf-repo-listings-2026-12-31.json', import.meta.url).pathname)}, 'utf8'));
    globalThis.fetch = async (url) => {
      const path = decodeURIComponent(new URL(url).pathname);
      if (path.startsWith('/api/models/')) { const repo = repos[path.slice(12)]; return new Response(JSON.stringify(repo || {}), { status: repo ? 200 : 401 }); }
      const [, id, name] = path.match(/^\\/([^/]+\\/[^/]+)\\/resolve\\/[a-f0-9]{40}\\/(.+)$/) || [];
      return name === 'config.json' && repos[id]?.config ? new Response(JSON.stringify(repos[id].config)) : new Response('', { status: 404 });
    };`)}`;
  const run = (...args) => spawnSync(process.execPath, ['--import', stub, new URL('../bin/fitllm.mjs', import.meta.url).pathname, ...args], { encoding: 'utf8' });
  const ok = run('hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M', '--gpu', 'RTX 4090');
  assert.equal(ok.status, 0, ok.stderr);
  assert.match(ok.stdout, /FITS — Qwen3\.8-27B-GGUF on RTX 4090 \(24GB\) @ UD-Q4_K_M/);
  assert.match(ok.stdout, /weights 14\.8 /); // 15.43 GiB 파일에서 입력 단어표 0.67을 뺀 몫
  assert.match(ok.stdout, /weights are the real size of the UD-Q4_K_M file in unsloth\/Qwen3\.8-27B-GGUF; structure from Qwen\/Qwen3\.8-27B/);
  const xl = JSON.parse(run('unsloth/Qwen3.8-27B-GGUF', '--gpu', 'RTX 4090', '--quant', 'UD-Q4_K_XL', '--json').stdout);
  assert.deepEqual([xl.quant, xl.breakdown.paramGB, xl.modelSource.file, xl.modelSource.baseModel], ['UD-Q4_K_XL', 15.82, { tier: 'UD-Q4_K_XL', bytes: 17_659_407_264 }, 'Qwen/Qwen3.8-27B']);
  const only = run('ggml-org/gpt-oss-120b-GGUF', '--gpu', 'RTX 4090'); // 파일이 하나뿐인 저장소
  assert.equal(only.status, 1, only.stderr);
  assert.match(only.stdout, /WON'T FIT — gpt-oss-120b-GGUF on RTX 4090 \(24GB\) @ MXFP4/);
  const missing = run('ggml-org/gpt-oss-120b-GGUF:Q4_K_M', '--gpu', 'RTX 4090');
  assert.equal(missing.status, 2);
  assert.match(missing.stderr, /no Q4_K_M file.*MXFP4/);
  const mac = run('mlx-community/Qwen3.8-27B-4bit', '--mac', '64');
  assert.equal(mac.status, 0, mac.stderr);
  assert.match(mac.stdout, /@ 4-bit/);
  assert.match(mac.stdout, /weights 15\.0 /); // 14.95 GiB — 2.25.0은 8비트 25.4를 답했다(단계를 안 적으면)
  const clash = run('unsloth/Qwen3.8-27B-GGUF:Q4_K_M', '--gpu', 'RTX 4090', '--quant', 'Q8_0');
  assert.equal(clash.status, 2);
  assert.match(clash.stderr, /asks for Q4_K_M.*--quant Q8_0/);
  const helper = run('https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/mmproj-BF16.gguf', '--gpu', 'RTX 4090');
  assert.equal(helper.status, 2);
  assert.match(helper.stderr, /mmproj-BF16\.gguf is not the model itself/);
  // 목록에 있는 모델의 공식 주소에 단계를 붙인 것도 그 단계로 답한다
  const official = run('Qwen/Qwen3.8-27B:Q6_K', '--gpu', 'RTX 5090');
  assert.match(official.stdout, /Qwen 3\.8 27B on RTX 5090 \(32GB\) @ Q6_K/);
});

test('CLI: 프로그램이 죽어도 "안 돌아감(1)"으로 읽히지 않는다 — 알 수 없음(2)이다', () => {
  const cli = new URL('../bin/fitllm.mjs', import.meta.url).pathname;
  const crash = 'data:text/javascript,JSON.stringify=()=>{throw new Error("boom")}';
  const r = spawnSync(process.execPath, ['--import', crash, cli, 'Gemma 4 12b', '--gpu', 'RTX 4090', '--json'], { encoding: 'utf8' });
  assert.deepEqual([r.status, /boom/.test(r.stderr)], [2, true]);
  const broken = spawnSync(process.execPath, [cli, 'not-a-model\nsecond line', '--gpu', 'RTX 4090'], { encoding: 'utf8' });
  assert.deepEqual([broken.status, /unknown model/.test(broken.stderr)], [2, true]);
});

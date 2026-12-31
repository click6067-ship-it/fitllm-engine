// `fitllm scan` — 설치된 모델을 읽어 판정한다.
//
// ⚠️ 이 테스트가 증명하지 **못하는** 것: 진짜 Ollama/LM Studio 와 붙는가.
// 이 개발 머신에는 둘 다 설치돼 있지 않다. 종단 검증은 CI 가 실제 Ollama 를 띄워서 한다
// (.github/workflows/verify-install-paths.yml 의 ollama-scan job). 픽스처 통과를
// "런타임 검증됨"으로 읽지 말 것.
import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { listOllama, listLmStudio } from '../bin/scan-providers.mjs';
import {
  buildScan, renderScan, catalogQueryFor, resolveInstalled, detectDevice,
} from '../bin/scan.mjs';
import { detectHardware } from '../bin/detect-hardware.mjs';
import { GPUS, LOCAL_MODELS, appleDevice, gpuDevice, ollamaFile, simulate } from '../engine.js';

// 공식 GET /api/tags 스키마 그대로(ollama/docs/api.md).
const OLLAMA_TAGS = {
  models: [
    {
      name: 'qwen3:0.6b',
      model: 'qwen3:0.6b',
      modified_at: '2026-09-20T08:06:48.639712648-07:00',
      size: 522653484,
      digest: '0a8c266910232fd3291e71e5ba1e058cc5af9d411192cf88b6d30e92b6e73163',
      details: {
        parent_model: '', format: 'gguf', family: 'qwen3', families: ['qwen3'],
        parameter_size: '0.6B', quantization_level: 'Q4_K_M',
      },
    },
    {
      name: 'some-unknown-model:latest',
      model: 'some-unknown-model:latest',
      size: 7200000000,
      digest: 'deadbeef',
      details: { format: 'gguf', family: 'mystery', parameter_size: '12B', quantization_level: 'Q5_K_M' },
    },
  ],
};

const okResponse = (body) => ({ ok: true, json: async () => body });

test('scanReadsOfficialOllamaSchema: 공식 스키마를 그대로 읽고 기형 항목만 버린다', async () => {
  const withJunk = { models: [...OLLAMA_TAGS.models, null, 42, { details: {} }, { name: '' }] };
  const result = await listOllama({ fetchImpl: async () => okResponse(withJunk), env: {} });
  assert.equal(result.ok, true);
  // 기형 4개는 버리고 정상 2개만 — 한 줄이 이상하다고 나머지를 못 보게 하지 않는다.
  assert.equal(result.models.length, 2);
  assert.deepEqual(result.models[0], {
    id: 'qwen3:0.6b', sizeBytes: 522653484, quant: 'Q4_K_M',
    paramSizeLabel: '0.6B', family: 'qwen3', format: 'gguf',
  });
});

test('scanOnlyTalksToLoopback: 외부 호스트를 부르지 않는다', async () => {
  const calls = [];
  const spy = async (url, init) => { calls.push({ url, method: init?.method }); return okResponse({ models: [] }); };

  await listOllama({ fetchImpl: spy, env: {} });
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /^http:\/\/127\.0\.0\.1:11434\/api\/tags$/);
  assert.equal(calls[0].method, 'GET', '조회 말고 다른 메서드를 쓰면 런타임을 건드릴 수 있다');

  // OLLAMA_HOST 는 존중하되 루프백이 아니면 **호출 자체를 안 한다**.
  calls.length = 0;
  const remote = await listOllama({ fetchImpl: spy, env: { OLLAMA_HOST: 'http://evil.example.com:11434' } });
  assert.equal(calls.length, 0, '루프백이 아닌 호스트로 나갔다');
  assert.equal(remote.ok, false);
  assert.match(remote.note, /loopback/);

  calls.length = 0;
  await listOllama({ fetchImpl: spy, env: { OLLAMA_HOST: 'localhost:11434' } });
  assert.equal(calls.length, 1, '정상 루프백 표기는 허용돼야 한다');
});

test('scanTreatsAbsentRuntimeAsNormal: 꺼져 있으면 에러가 아니라 ok:false 다', async () => {
  const refused = await listOllama({ fetchImpl: async () => { throw new Error('ECONNREFUSED'); }, env: {} });
  assert.deepEqual(refused, { provider: 'ollama', ok: false, models: [], note: 'not running' });

  const missing = listLmStudio({ execImpl: () => { throw new Error('ENOENT'); } });
  assert.equal(missing.ok, false);
  assert.match(missing.note, /not found/);

  const garbled = listLmStudio({ execImpl: () => 'not json at all' });
  assert.equal(garbled.ok, false);
  assert.equal(garbled.models.length, 0);
});

test('scanNeverGuessesAnUnmappedModel: 매핑 실패는 숫자가 아니라 사실로 답한다', async () => {
  const scan = await buildScan({
    fetchImpl: async () => okResponse(OLLAMA_TAGS),
    execImpl: () => { throw new Error('ENOENT'); },
    device: gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')),
  });
  const items = scan.providers.find((p) => p.provider === 'ollama').models;

  const known = items.find((i) => i.installedId === 'qwen3:0.6b');
  assert.equal(known.catalogModel, 'Qwen3-0.6B');
  assert.equal(known.resolution, 'resolved');
  assert.ok(known.fit && known.fit.verdict, '카탈로그에 있는 모델은 판정이 나와야 한다');

  const unknown = items.find((i) => i.installedId === 'some-unknown-model:latest');
  assert.equal(unknown.catalogModel, null);
  assert.equal(unknown.fit, null, '모르는 모델에 판정을 붙이면 안 된다');
  // 런타임이 알려준 측정된 사실은 그대로 남는다.
  assert.equal(unknown.reported.sizeBytes, 7200000000);
  assert.equal(unknown.reported.quant, 'Q5_K_M');

  const text = renderScan(scan);
  assert.match(text, /not in the catalog, no verdict/);
  assert.match(text, /on disk: 6\.7 GB · Q5_K_M/);
  // 미매핑 항목 줄에 GB 판정 수치가 섞이면 안 된다.
  assert.doesNotMatch(text, /some-unknown-model[^\n]*(FITS|TIGHT|WON'T FIT)/);
});

test('scanDoesNotClaimEmptyWhenNothingAnswered: 아무 provider 도 없으면 단정하지 않는다', async () => {
  const scan = await buildScan({
    fetchImpl: async () => { throw new Error('ECONNREFUSED'); },
    execImpl: () => { throw new Error('ENOENT'); },
    device: null,
  });
  assert.equal(scan.availableProviders.length, 0);
  const text = renderScan(scan);
  assert.match(text, /No supported runtime answered/);
  assert.doesNotMatch(text, /no models installed|설치된 모델 없음/i);
  // 다음에 뭘 하면 되는지까지 있어야 안내가 완성된다.
  assert.match(text, /fitllm "Gemma 4 31b" --detect/);
});

test('scanWithoutHardwareListsButDoesNotJudge: 감지 실패 시 판정을 지어내지 않는다', async () => {
  const scan = await buildScan({
    fetchImpl: async () => okResponse(OLLAMA_TAGS),
    execImpl: () => { throw new Error('ENOENT'); },
    device: null,
  });
  assert.equal(scan.device, null);
  for (const item of scan.providers.find((p) => p.provider === 'ollama').models) {
    assert.equal(item.fit, null);
  }
  const text = renderScan(scan);
  assert.match(text, /not detected/);
  assert.match(text, /no hardware detected/);
});

test('scanJsonCarriesTheSameFacts: --json 이 사람용 출력과 같은 사실을 담는다', async () => {
  const scan = await buildScan({
    fetchImpl: async () => okResponse(OLLAMA_TAGS),
    execImpl: () => { throw new Error('ENOENT'); },
    device: gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')),
  });
  const serialized = JSON.stringify(scan);
  for (const key of ['provider', 'installedId', 'catalogModel', 'resolution', 'fit', 'reported']) {
    assert.ok(serialized.includes(`"${key}"`), `--json 스키마에 ${key} 가 없다`);
  }
  assert.equal(scan.installedCount, 2);
  assert.deepEqual(scan.availableProviders, ['ollama']);
});

test('scanIdMapping: 태그와 네임스페이스를 떼고 해석한다', () => {
  // 태그는 보존한다 — Ollama 에서 :0.6b 는 모델 정체성이고, 떼면 ambiguous 가 된다.
  assert.equal(catalogQueryFor('qwen3:0.6b'), 'qwen3:0.6b');
  assert.equal(catalogQueryFor(''), '');
  assert.equal(resolveInstalled('qwen3:0.6b').model?.name, 'Qwen3-0.6B');
  // 해석기가 모르면 모르는 것 — 비슷한 이름을 갖다 붙이지 않는다.
  assert.equal(resolveInstalled('totally-made-up:7b').status, 'unresolved');
  assert.equal(resolveInstalled('totally-made-up:7b').model, null);
});

test('files pulled from Hugging Face keep their model: only the words about the file are dropped', () => {
  for (const [id, name] of [
    ['hf.co/unsloth/GLM-4.7-Flash-GGUF:Q4_K_M', 'GLM-4.7-Flash'], ['hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL', 'Qwen 3.8 27B'], ['lmstudio-community/Gemma-4-31b-GGUF', 'Gemma 4 31b'],
    ['hf.co/bartowski/zai-org_GLM-4.7-Flash-GGUF:Q4_K_M', 'GLM-4.7-Flash'], ['mradermacher/Qwen3.6-27B-i1-GGUF', 'Qwen 3.6 27B'],
    ['lmstudio-community/Qwen3.8-27B-MLX-4bit', 'Qwen 3.8 27B'], ['mlx-community/Qwen3.8-27B-4bit', 'Qwen 3.8 27B'], ['qwen3.8:27b-q8_0', 'Qwen 3.8 27B'],
  ]) assert.equal(resolveInstalled(id).model?.name, name, id);
  // 낱말이 더 있으면 다른 모델이다
  for (const id of ['hf.co/someone/Qwen3.8-27B-abliterated-GGUF:Q4_K_M', 'mlx-community/Qwen3.8-27B-Distill-4bit', 'gemma4:latest']) assert.equal(resolveInstalled(id).model, null, id);
});

test('scanAddsNoSpeedClaim: 속도 주장을 싣지 않는다 (2026-06-05 봉인)', async () => {
  const scan = await buildScan({
    fetchImpl: async () => okResponse(OLLAMA_TAGS),
    execImpl: () => { throw new Error('ENOENT'); },
    device: gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')),
  });
  for (const text of [renderScan(scan), JSON.stringify(scan)]) {
    assert.doesNotMatch(text, /tok\/s|tokens per second|faster/i);
  }
});

test('scanDetectFailureIsNotFatal: 하드웨어 감지가 던져도 scan 은 죽지 않는다', () => {
  assert.equal(detectDevice({ detect: () => { throw new Error('nvidia-smi exploded'); } }), null);
});

// 가짜 장비 객체가 아니라 진짜 감지기의 출력으로 묶는다 — 2.25.0까지 scan은 감지기가 내지 않는 필드(gpu·unifiedMemoryGB)를 읽어
// 실제 컴퓨터에서 장비를 한 번도 인식하지 못했고, 위 테스트들은 device를 직접 넣어 그것을 보지 못했다.
const nvidia = (rows) => (options) => detectHardware({ ...options, platform: 'linux', arch: 'x64', env: {}, execFile: (cmd) => { if (cmd === 'nvidia-smi') return rows; throw new Error('ENOENT'); } });
const mac = (gb, brand) => (options) => detectHardware({ ...options, platform: 'darwin', arch: 'arm64', env: {}, execFile: (cmd, args) => { if (cmd !== 'sysctl') throw new Error('ENOENT'); return args.includes('hw.memsize') ? String(gb * 1024 ** 3) : brand; } });

test('scan recognises the machine that --detect recognises: one card, two cards, a Mac', async () => {
  const run = (detect) => buildScan({ fetchImpl: async () => okResponse(OLLAMA_TAGS), execImpl: () => { throw new Error('ENOENT'); }, detect });
  const one = await run(nvidia('NVIDIA GeForce RTX 4090, 24564\n'));
  assert.deepEqual(one.device, { label: 'RTX 4090 (24GB)', type: 'gpu', memoryGB: 24 });
  assert.equal(one.providers[0].models[0].fit.verdict, 'yes');
  assert.ok(one.providers[0].models[0].fit.maxContext > 8192);
  assert.equal((await run(nvidia('NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3090, 24576\n'))).device.memoryGB, 48);
  const m = await run(mac(36, 'Apple M5 Max'));
  assert.deepEqual(m.device, { label: 'M5 Max Mac (36GB unified memory)', type: 'apple', memoryGB: 36 });
  assert.equal(m.providers[0].models[0].fit.verdict, 'yes');
});

test('an installed model is judged at its own quantization, and by its size when the runtime does not name it', async () => {
  const tags = (level, size) => ({ models: [{ name: 'gemma4:31b', size, details: { quantization_level: level } }] });
  const run = async (level, size = 33e9) => (await buildScan({ fetchImpl: async () => okResponse(tags(level, size)), execImpl: () => { throw new Error('ENOENT'); }, device: gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')), resolver: () => ({ status: 'resolved', canonicalName: 'Gemma 4 31b' }) })).providers[0].models[0].fit;
  const q8 = await run('Q8_0');
  assert.equal(q8.quant, 'Q8_0');
  assert.equal(q8.verdict, 'no'); // 24GB 카드에 33GB 파일
  assert.equal((await run('Q4_K_M')).quant, 'Q4_K_M');
  assert.equal((await run('unknown')).quant, 'Q8_0'); // 33 GB짜리를 Q4_K_M(18 GB)으로 답하지 않는다
  assert.equal((await run('unknown', 18.7e9)).quant, 'Q4_K_M');
  assert.equal(await run('unknown', 122e9), null); // 어느 단계의 크기도 아니다(32비트 파일)
  assert.equal(await run('unknown', null), null); // 크기도 모른다
  assert.equal(await run('IQ2_XXS'), null); // 2비트 파일이 33 GB일 수 없다 — 이름만 같은 다른 모델이다
});

// 설치된 파일 하나를 카드 한 장에서
const onCard = async (name, size, level, { gpu = 'RTX 4090', ctx } = {}) => {
  const scan = await buildScan({
    fetchImpl: async () => okResponse({ models: [{ name, size, details: { format: 'gguf', quantization_level: level } }] }), execImpl: () => { throw new Error('ENOENT'); },
    device: gpuDevice(GPUS.find((g) => g.name === gpu)), ctx,
  });
  return { fit: scan.providers[0].models[0].fit, text: renderScan(scan) };
};

test('an installed file is counted at its own size, not at the size of the file people download most', async () => {
  // Ollama의 glm-4.7-flash는 17.7 GiB라 90,112토큰에서 넘친다. 2.25.0까지는 다른 파일의 크기로 "빠듯"이라고 했다
  const own = await onCard('glm-4.7-flash:latest', 19_019_269_280 + 1500, 'Q4_K_M', { ctx: 90112 });
  assert.deepEqual([own.fit.verdict, own.fit.quant], ['no', 'Q4_K_M']);
  // Ollama가 알려 주는 크기에는 이미지 인코더와 초안 모델이 들어 있고 함께 올라간다 — 이름으로 물은 답과 같다
  for (const [id, name, size] of [['gemma4:31b', 'Gemma 4 31b', 18_670_033_120 + 1_200_726_368 + 514_687_072], ['gemma4:e4b', 'Gemma 4 e4b', 5_493_439_296 + 991_552_256 + 98_653_280]]) {
    const asked = simulate(ollamaFile(LOCAL_MODELS.find((m) => m.name === name)).model, gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')), 8192, { weightBpw: 4.8944, kvBits: 16 });
    const { fit } = await onCard(id, size + 1300, 'Q4_K_M'); // 나머지 = 채팅 양식과 설정
    assert.ok(Math.abs(fit.usedGB - asked.used) < 1e-5, `${id} ${fit.usedGB} ${asked.used}`);
  }
  // 우리 단계표에 없는 형식도 크기를 아니까 답한다
  assert.deepEqual([(await onCard('gpt-oss:20b', 13_793_422_816, 'MXFP4')).fit.quant, (await onCard('gemma4:31b', 9e9, 'IQ2_XXS')).fit.quant], ['MXFP4', 'IQ2_XXS']);
});

test('a size that cannot be this model gets no verdict and says why', async () => {
  // Ollama의 클라우드 모델은 목록에 몇백 바이트짜리로 나온다 — 이 컴퓨터에서 돌지 않는다
  const cloud = await onCard('gpt-oss:120b', 384, 'MXFP4');
  assert.equal(cloud.fit, null);
  assert.match(cloud.text, /gpt-oss:120b +→ +gpt-oss-120b +\(no verdict: 0\.0 GB on disk is not the size of this model at MXFP4\)/);
  assert.doesNotMatch(cloud.text, /no hardware detected|FITS|TIGHT|WON'T/);
});

// LM Studio의 목록 하나를 장비 하나에서
const fromLmStudio = async (entry, device, ctx) => {
  const scan = await buildScan({ fetchImpl: async () => { throw new Error('off'); }, execImpl: () => JSON.stringify([entry]), device, ctx });
  return { ...scan.providers.flatMap((p) => p.models)[0], text: renderScan(scan) };
};

test('an installed safetensors or MLX model has no table outside the card', async () => {
  // 조회표를 카드 밖에 두는 것은 llama.cpp의 GGUF뿐이다: "빠듯"이라고 했지만 전체를 올리면 17.7/16
  const card = gpuDevice(GPUS.find((g) => g.name === 'RTX 4060 Ti 16GB'));
  const e4b = await fromLmStudio({ modelKey: 'google/gemma-4-E4B-it', format: 'safetensors', quantization: 'BF16', sizeBytes: 15_992_312_980 }, card);
  assert.deepEqual([e4b.fit.verdict, e4b.fit.usedGB.toFixed(2)], ['no', '17.68']);
  // 비트 수로 적힌 맥의 모델은 MLX다 — 형식을 알려 주지 않는 런타임에서도
  const [named, unnamed] = await Promise.all([{ format: 'mlx' }, {}].map((format) => fromLmStudio({ modelKey: 'mlx-community/Qwen3.8-27B-4bit', quantization: '4bit', sizeBytes: 16_054_541_349, ...format }, appleDevice(36), 131072)));
  assert.deepEqual([unnamed.fit.verdict, unnamed.fit.usedGB.toFixed(2)], ['no', '46.22']);
  assert.deepEqual(unnamed.fit, named.fit);
});

test('an Ollama model whose size is not reported is counted as the file Ollama downloads', async () => {
  // 가장 많이 받는 파일로 "빠듯"(23.9/24)이라고 했다
  const own = await onCard('glm-4.7-flash:latest', null, 'Q4_K_M', { ctx: 90112 });
  assert.deepEqual([own.fit.verdict, own.fit.usedGB.toFixed(2)], ['no', '24.54']);
  // 이름이 같아도 다른 사람이 올렸거나 Hugging Face에서 받은 파일은 Ollama의 파일이 아니다
  for (const id of ['someone/glm-4.7-flash:latest', 'hf.co/unsloth/GLM-4.7-Flash-GGUF:Q4_K_M']) assert.equal((await onCard(id, null, 'Q4_K_M', { ctx: 90112 })).fit.verdict, 'tight', id);
});

test('a context the model cannot read gets no verdict', async () => {
  const long = await onCard('qwen3:0.6b', 522_640_096, 'Q4_K_M', { ctx: 131072 });
  assert.equal(long.fit, null); // "들어간다"와 maxContext 40,960을 함께 적었다
  assert.match(long.text, /qwen3:0\.6b +→ +Qwen3-0\.6B +\(no verdict: it reads 41K tokens at most, less than the 131K asked for\)/);
  assert.equal((await onCard('qwen3:0.6b', 522_640_096, 'Q4_K_M', { ctx: 40960 })).fit.verdict, 'yes');
});

test('LM Studio reports the precision as { name, bits }', async () => {
  // https://github.com/lmstudio-ai/lmstudio-js/blob/main/packages/lms-shared-types/src/Quantization.ts (2026-12-31에 읽음)
  const lms = (quantization) => buildScan({
    fetchImpl: async () => { throw new Error('off'); }, execImpl: () => JSON.stringify([{ type: 'llm', modelKey: 'google/gemma-4-31b', format: 'gguf', sizeBytes: 33e9, quantization }]),
    device: gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')), resolver: () => ({ status: 'resolved', canonicalName: 'Gemma 4 31b' }),
  });
  const fit = async (q) => (await lms(q)).providers.flatMap((p) => p.models)[0];
  assert.deepEqual([(await fit({ name: 'Q8_0', bits: 8 })).fit.quant, (await fit({ name: 'Q8_0', bits: 8 })).reported.quant], ['Q8_0', 'Q8_0']);
  assert.equal((await fit(undefined)).fit.quant, 'Q8_0');
  // 맥의 MLX 모델은 비트 수로 적혀 온다
  const onMac = await buildScan({
    fetchImpl: async () => { throw new Error('off'); }, execImpl: () => JSON.stringify([{ modelKey: 'mlx-community/gemma-4-31b', format: 'safetensors', sizeBytes: 33e9, quantization: { name: '8bit', bits: 8 } }]),
    device: appleDevice(64), resolver: () => ({ status: 'resolved', canonicalName: 'Gemma 4 31b' }),
  });
  assert.equal(onMac.providers.flatMap((p) => p.models)[0].fit.quant, '8-bit');
});

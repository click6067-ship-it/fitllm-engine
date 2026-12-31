// 붙여넣은 실행 명령은 그 명령이 하는 대로 센다. 메모리를 바꾸는 옵션은 세거나, 셀 수 없으면 답하지 않는다(종료 코드 2) —
// 말없이 버리면 다른 실행의 "들어간다"가 된다. 근거는 그 프로그램들의 소스다(2026-12-31에 읽음):
//   Ollama v0.40.26 llm/llama_server.go(인코더와 초안 모델을 언제나 함께 올린다) · llama.cpp v1.2.0 common/arg.cpp(-c 0 · -hf) · common/download.cpp(인코더 고르기)
//   vLLM v0.36.0 config/parallel.py(카드 한 장이 기본) · config/model.py(--max-model-len이 없으면 모델의 문맥 전체) · mlx-lm bd0c171 utils.py(NVFP4는 그대로 올린다)
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GPUS, LOCAL_MODELS, assertCounted, combineGpus, gpuDevice, hfBuildFor, hfBuilds, modelFromHfRepo, readModelInput } from '../engine.js';

const CLI = fileURLToPath(new URL('../bin/fitllm.mjs', import.meta.url));
const GIB = 1024 ** 3;
const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
const { ollama: OLLAMA } = read('./fixtures/gguf-public-files-2026-12-31.json');
const { repos } = read('./fixtures/hf-repo-listings-2026-12-31.json');
const cli = (...args) => spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });
const json = (...args) => { const r = cli(...args, '--json'); assert.ok(r.stdout, `${args.join(' ')}: ${r.stderr}`); return { exit: r.status, ...JSON.parse(r.stdout) }; };
const refused = (args, why) => { const r = cli(...args); assert.deepEqual([r.status, r.stdout], [2, ''], args.join(' ')); assert.match(r.stderr, why, args.join(' ')); };
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const card = (name) => GPUS.find((g) => g.name === name);
// 저장소 목록 하나만 답하는 네트워크
const withRepo = (id, listing = repos[id]) => {
  const { config, ...metadata } = { sha: 'e'.repeat(40), id, ...listing };
  const answer = `(path) => path.startsWith('/api/models/') ? Response.json(${JSON.stringify(metadata)}) : path.endsWith('/config.json') && ${Boolean(config)} ? Response.json(${JSON.stringify(config ?? null)}) : new Response('', { status: path.endsWith('.index.json') ? 404 : 503 })`;
  const stub = `data:text/javascript,${encodeURIComponent(`globalThis.fetch = async (url) => (${answer})(new URL(url).pathname);`)}`;
  return (...args) => spawnSync(process.execPath, ['--import', stub, CLI, ...args], { encoding: 'utf8' });
};

test('the prompt is not part of the command', () => {
  // 프롬프트 속 Qwen을 세서 gpt-oss-120b가 24GB 카드에 "들어간다"고 했다
  for (const [text, name] of [
    ['ollama run gpt-oss:120b "Explain Qwen/Qwen3.8-27B"', 'gpt-oss:120b'], ['ollama run gpt-oss:120b Explain Qwen/Qwen3.8-27B', 'gpt-oss:120b'],
    ['ollama run --verbose --format json --keepalive 5m gemma4:e4b "hi"', 'gemma4:e4b'], ['ollama run --think=high gpt-oss:20b', 'gpt-oss:20b'],
    ['ollama run \\\n  gpt-oss:20b', 'gpt-oss:20b'], ['ollama pull library/gpt-oss:20b', 'gpt-oss:20b'],
  ]) {
    const { ref, ollama, ...asked } = readModelInput(text);
    assert.deepEqual([asked.name, ref, ollama], [name, null, true], text);
  }
  const r = json('ollama run gpt-oss:120b "Explain Qwen/Qwen3.8-27B"', '--gpu', 'RTX 4090');
  assert.deepEqual([r.model, r.verdict, r.exit], ['gpt-oss-120b', 'no', 1]);
  const said = readModelInput(`llama-cli -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M -p "compare -c 0 with -m google/gemma-4-31B-it, it's new"`);
  assert.deepEqual([said.ref.id, said.wholeCtx], ['unsloth/Qwen3.8-27B-GGUF', undefined]);
  assert.equal(readModelInput('mlx_lm.generate --prompt Qwen/Qwen3.8-27B').ref, null);
});

test('the same program under its other names', () => {
  // llama.cpp 1.x의 README가 권하는 명령: llama serve · llama cli (app/llama.cpp). 경로와 python -m을 붙인 명령도 같은 명령이다
  const same = (texts, seen) => { for (const text of texts) assert.deepEqual(seen(readModelInput(text)), seen(readModelInput(texts[0])), text); };
  same(['llama-server -hf unsloth/Qwen3.8-27B-GGUF -c 8192', 'llama serve -hf unsloth/Qwen3.8-27B-GGUF -c 8192', 'llama server -hf unsloth/Qwen3.8-27B-GGUF -c 8192', './build/bin/llama-server -hf unsloth/Qwen3.8-27B-GGUF -c 8192',
    '.\\llama-server.exe -hf unsloth/Qwen3.8-27B-GGUF -c 8192', 'sudo ~/llama.cpp/llama-server -hf unsloth/Qwen3.8-27B-GGUF -c 8192'], (a) => a);
  same(['llama-cli -hf unsloth/Qwen3.8-27B-GGUF', 'llama cli -hf unsloth/Qwen3.8-27B-GGUF'], (a) => a);
  same(['vllm serve Qwen/Qwen3.8-27B', 'uv run vllm serve Qwen/Qwen3.8-27B', 'python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3.8-27B', 'python3 -m vllm.entrypoints.cli.main serve Qwen/Qwen3.8-27B'], (a) => a);
  same(['mlx_lm.generate --model Qwen/Qwen3.8-27B', 'mlx_lm generate --model Qwen/Qwen3.8-27B', 'python -m mlx_lm.generate -m 512 --model Qwen/Qwen3.8-27B'], (a) => a); // mlx-lm의 -m은 답의 길이다
  assert.equal(readModelInput('/models/llama-3').name, '/models/llama-3'); // 경로 하나는 명령이 아니다
  // 저장소 이름 그대로 받아 둔 폴더(hf download --local-dir unsloth/X-GGUF)의 파일은 그 저장소의 그 파일이다
  const local = readModelInput('./llama.cpp/llama-cli --model unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf --ctx-size 16384').ref;
  assert.deepEqual([local.id, local.file, local.tier], ['unsloth/Qwen3.8-27B-GGUF', 'Qwen3.8-27B-UD-Q4_K_XL.gguf', 'UD-Q4_K_XL']);
});

test('llama-server opens four chat slots unless the command says how many', () => {
  // 슬라이딩 창과 순환 상태는 슬롯마다 따로 둔다: Gemma 4 31B는 한 칸에 50층 × 2 × 16 × 256 × 2 B, 칸 = 창 1,024 × 슬롯 + 512 (kv_unified) 또는 슬롯마다 1,536
  const used = (command) => json(`${command} -m gemma-4-31B-it-Q4_K_M.gguf -c 32768`, '--gpu', 'RTX 4090').usedGB;
  const cells = (n) => (n * 50 * 2 * 16 * 256 * 2) / GIB;
  const one = used('llama-server -np 1');
  for (const [command, more] of [['llama-cli', 0], ['llama-server', 3 * 1024], ['llama serve', 3 * 1024], ['llama-server -np 4', 3 * 1536], ['llama-server -np 4 -kvu', 3 * 1024], ['llama-server --parallel 2', 1536]]) {
    assert.ok(Math.abs(used(command) - one - cells(more)) < 0.011, `${command}: ${used(command)} ${one}`);
  }
  assert.equal(used('llama-cli'), json('Gemma 4 31b', '--gpu', 'RTX 4090', '--ctx', '32768').usedGB);
  const four = cli('llama-server -m gemma-4-31B-it-Q4_K_M.gguf -c 32768', '--gpu', 'RTX 4090').stdout;
  assert.match(four, /counted for 4 chat slots, which llama-server opens by default: 2\.3 GB more than one \(-np 1\)/);
  assert.doesNotMatch(four, /llamacpp-one-chat-slot/);
  assert.equal(json('llama-server -m gemma-4-31B-it-Q4_K_M.gguf', '--gpu', 'RTX 4090').chatSlots, 4);
  const few = cli('llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf', '--gpu', 'RTX 4090').stdout; // 창도 순환 상태도 없다 — 할 말이 아니다
  assert.doesNotMatch(few, /chat slot/);
  // Qwen의 순환 상태도 네 벌이다
  const state = (n) => json(`llama-server -m Qwen3.8-27B-Q4_K_M.gguf -np ${n}`, '--gpu', 'RTX 4090').breakdown.linearStateGB;
  assert.ok(Math.abs(state(4) - 4 * state(1)) < 0.03 && state(1) > 0.1, `${state(4)} ${state(1)}`);
  // 최대 문맥도 같은 셈이다
  const reach = (n) => json(`llama-server -m gemma-4-31B-it-Q4_K_M.gguf -np ${n}`, '--gpu', 'RTX 4090').maxContext;
  assert.ok(reach(1) > reach(4));
});

test('no receipt link when the page behind it would count something else', () => {
  const link = (...args) => /receipt: https/.test(cli(...args).stdout);
  assert.equal(link('llama-server -m gemma-4-31B-it-Q4_K_M.gguf', '--gpu', 'RTX 4090'), false); // 영수증은 슬롯 하나로 센다
  assert.equal(link('llama-server -m gemma-4-31B-it-Q4_K_M.gguf -np 1', '--gpu', 'RTX 4090'), true);
  assert.equal(link('llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf', '--gpu', 'RTX 4090'), true); // 슬롯이 늘어도 같은 크기다
  assert.equal(link('mlx_lm.generate --model Qwen/Qwen3.8-27B --prefill-step-size 512', '--mac', '128', '--ctx', '65536'), false);
  assert.equal(link('mlx_lm.generate --model Qwen/Qwen3.8-27B', '--mac', '128', '--ctx', '65536'), true);
  assert.equal(link('mlx_lm.generate --model openai/gpt-oss-20b', '--mac', '32'), false); // 4비트 출시본 — 영수증은 4·8·16비트만 안다
});

test('a command that asks for the whole context of the model is counted at that length', () => {
  // -c 0은 "모델의 문맥 전체"인데 8K의 답을 주었다
  const zero = json('llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf -np 1 --fit off -c 0', '--gpu', 'RTX 3060 8GB');
  assert.deepEqual([zero.ctx, zero.verdict, zero.exit], [131072, 'no', 1]);
  assert.equal(json('llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf --fit off', '--gpu', 'RTX 4090').ctx, 131072); // -c가 없으면 전체인데, 들어가게 줄여 주는 --fit을 껐다
  assert.equal(json('llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf', '--gpu', 'RTX 4090').ctx, 8192);
  // vLLM은 --max-model-len이 없으면 모델의 문맥 전체를 잡을 수 있어야 켜진다
  const vllm = json('vllm serve google/gemma-4-E2B-it', '--gpu', 'RTX 4060 Ti 16GB');
  assert.equal(vllm.ctx, row('Gemma 4 e2b').maxContext);
  assert.match(cli('vllm serve google/gemma-4-E2B-it', '--gpu', 'RTX 4060 Ti 16GB').stdout, /131K tokens: vLLM takes the whole context of the model unless the command has --max-model-len/);
  assert.equal(json('vllm serve google/gemma-4-E2B-it --max-model-len 32K', '--gpu', 'RTX 4060 Ti 16GB').ctx, 32768);
  for (const longest of ['auto', '-1']) assert.equal(json(`vllm serve google/gemma-4-E2B-it --max-model-len ${longest}`, '--gpu', 'RTX 4060 Ti 16GB').ctx, 8192); // 들어가는 만큼 줄인다
  assert.equal(json('vllm serve google/gemma-4-E2B-it', '--gpu', 'RTX 4060 Ti 16GB', '--ctx', '16384').ctx, 16384); // --ctx로 정해 물은 것
});

test('the cache precision in the command counts', () => {
  const at = (options) => json(`llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf -c 131072 ${options}`, '--gpu', 'RTX 4070 Ti SUPER').kvBits;
  assert.deepEqual([at(''), at('-ctk q8_0 -ctv q8_0'), at('--cache-type-k q4_0 --cache-type-v q4_0'), at('-ctk q8_0'), at('-ctk q4_0 -ctv q8_0')], [16, 8, 4, 16, 8]); // 한쪽만 줄이면 큰 쪽으로 센다
  assert.equal(json('mlx_lm.generate --model Qwen/Qwen3-0.6B --kv-bits 8', '--mac', '16').kvBits, 8);
  refused(['llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf -ctk q8_0 -ctv q8_0', '--gpu', 'RTX 4090', '--kv', '16'], /asks for an 8-bit cache, but you also passed --kv 16/);
});

test('vLLM uses one card unless the command says otherwise', () => {
  // 두 장을 합쳐 "들어간다"고 했지만 그 명령은 한 장만 쓴다
  const serve = 'vllm serve google/gemma-4-E2B-it --max-model-len 8192';
  refused([`${serve} --tensor-parallel-size 1`, '--gpu', 'RTX 4060', '--count', '2'], /this vLLM command uses 1 card, not 2: add --tensor-parallel-size 2/);
  refused([serve, '--gpu', 'RTX 4060', '--count', '2'], /uses 1 card, not 2/);
  refused([`${serve} -tp 2`, '--gpu', 'RTX 4060'], /this vLLM command uses 2 cards, not 1: ask about 2 of them/);
  assert.equal(json(`${serve} -tp 2`, '--gpu', 'RTX 4060', '--count', '2').memoryGB, 16);
  assert.equal(json(`${serve} --tensor-parallel-size=2 --pipeline-parallel-size 2`, '--gpu', 'RTX 4060', '--count', '4').memoryGB, 32);
  assert.doesNotMatch(cli('vllm serve Qwen/Qwen3.8-27B', '--gpu', 'RTX PRO 6000 Blackwell').stdout, /llamacpp-one-chat-slot/); // llama.cpp의 슬롯 이야기는 vLLM의 답이 아니다
  // 카드마다 같은 몫을 주므로 다른 카드를 섞으면 작은 쪽이 먼저 찬다
  refused([`${serve} -tp 2`, '--gpu', '5090 + 3090'], /vLLM gives every card the same share/);
  assert.equal(readModelInput('docker run --gpus all -p 8000:8000 vllm/vllm-openai:latest --model Qwen/Qwen3.8-27B').released, true);
  assert.equal(readModelInput('docker run --gpus all ghcr.io/someone/server --model Qwen/Qwen3.8-27B').name, ''); // 무엇을 돌리는지 모르는 컨테이너
});

test('an option that changes the memory in a way we do not count gets no answer, and the option is named', () => {
  for (const [command, option] of [
    ['vllm serve Qwen/Qwen3.8-27B --dtype float32 --max-model-len 8192', '--dtype float32'], ['vllm serve Qwen/Qwen3.8-27B --quantization bitsandbytes', '--quantization bitsandbytes'],
    ['vllm serve Qwen/Qwen3.8-27B --gpu-memory-utilization 0.5', '--gpu-memory-utilization 0.5'], ['vllm serve Qwen/Qwen3.8-27B -dp 2', '-dp 2'],
    ['llama-server -m Qwen3.8-27B-Q4_K_M.gguf -md small.gguf', '-md small.gguf'], ['llama-server -hf unsloth/Qwen3.8-27B-GGUF -hfd unsloth/Qwen3-0.6B-GGUF', '-hfd unsloth/Qwen3-0.6B-GGUF'],
    ['llama-server -m Qwen3.8-27B-Q4_K_M.gguf --spec-type draft-mtp', '--spec-type draft-mtp'], ['llama-mtmd-cli -m Qwen3.8-27B-Q4_K_M.gguf --mmproj eyes.gguf', '--mmproj eyes.gguf'],
    ['llama-server -m Qwen3.8-27B-Q4_K_M.gguf -ub 4096', '-ub 4096'], ['llama-server -m Qwen3.8-27B-Q4_K_M.gguf -ctk f32', '-ctk f32'],
    ['mlx_lm.generate --model Qwen/Qwen3.8-27B --draft-model Qwen/Qwen3-0.6B', '--draft-model Qwen/Qwen3-0.6B'], ['mlx_lm.generate --model Qwen/Qwen3-0.6B --kv-bits 6', '--kv-bits 6'],
    ['llama-server -m gemma-4-31B-it-Q4_K_M.gguf --swa-full -np 1', '--swa-full'], ['llama-server -m Qwen3.8-27B-Q4_K_M.gguf -fa off', '-fa off'], ['llama-server -m Qwen3.8-27B-Q4_K_M.gguf --lora mine.gguf', '--lora mine.gguf'],
    ['vllm serve Qwen/Qwen3.8-27B -q bitsandbytes', '-q bitsandbytes'], ['vllm serve Qwen/Qwen3.8-27B --kv-cache-memory-bytes 4G', '--kv-cache-memory-bytes 4G'], ['vllm serve Qwen/Qwen3.8-27B --enable-lora --max-loras 4', '--enable-lora'],
    ['vllm serve Qwen/Qwen3.8-27B -sc \'{"method":"mtp","num_speculative_tokens":2}\'', '-sc {"method":"mtp","num_speculative_tokens":2}'],
  ]) {
    refused([command, ...(command.startsWith('mlx') ? ['--mac', '64'] : ['--gpu', 'RTX PRO 6000 Blackwell'])], new RegExp(`${option.replace(/[.{}]/g, '\\$&')} changes how much memory this command needs`));
  }
  // 메모리를 바꾸지 않는 값은 그대로 답한다
  for (const options of ['--dtype bfloat16', '--dtype auto', '--gpu-memory-utilization 0.95']) assert.equal(json(`vllm serve google/gemma-4-E2B-it --max-model-len 8192 ${options}`, '--gpu', 'RTX 4090').exit, 0, options);
  for (const options of ['-ub 512', '-ctk f16', '--spec-type none', '-ngl 99 -fa on --jinja', '--draft-max 16']) assert.equal(json(`llama-server -m Qwen3-0.6B-Q4_K_M.gguf ${options}`, '--gpu', 'RTX 4090').exit, 0, options);
});

test('a command that keeps part of the model off the card is not answered for the whole model on the card', () => {
  const card = ['--gpu', 'RTX 4070'];
  for (const option of ['-ngl 20', '-ncmoe 30', '--cpu-moe', '-nkvo', '-ot ".ffn_.*_exps.=CPU"', '-dev none']) {
    refused([`llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf ${option} -c 8192`, ...card], new RegExp(`${option.split(' ')[0]}.* keeps part of the model off the card.*--system-ram`));
  }
  refused(['vllm serve Qwen/Qwen3.8-27B --cpu-offload-gb 20', '--gpu', 'RTX 4090'], /--cpu-offload-gb 20 keeps part of the model off the card/);
  refused(['lms load qwen/qwen3.8-27b --gpu 0.5', '--gpu', 'RTX 4070'], /--gpu 0\.5 keeps part of the model off the card/);
  assert.equal(json('lms load qwen/qwen3.8-27b --gpu max --context-length 8192', '--gpu', 'RTX 4090').chatSlots, 4);
  // 층을 전부 올리는 값은 그대로 답한다. 맥은 메모리가 하나라 어디에 두든 같다
  const layers = row('Qwen 3.6 35B-A3B').layerCount;
  for (const all of ['99', 'all', 'auto', String(layers), String(layers + 1)]) assert.equal(cli(`llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf -ngl ${all}`, ...card).status, 1, all);
  assert.equal(json('llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf -ncmoe 30', '--mac', '64').exit, 0);
  // 붙여넣은 저장소도 층 수를 읽은 뒤 확인한다
  const pasted = withRepo('unsloth/Qwen3.8-27B-GGUF')('llama-server -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M -ngl 40', '--gpu', 'RTX 4070');
  assert.deepEqual([pasted.status, pasted.stdout], [2, '']);
  assert.match(pasted.stderr, /-ngl 40 keeps part of the model off the card/);
});

test('mlx-lm: the step it reads the prompt in and the cap on the cache count', () => {
  const run = withRepo('mlx-community/Qwen3.8-27B-4bit');
  const used = (options) => { const r = run(`mlx_lm.generate --model mlx-community/Qwen3.8-27B-4bit ${options}`, '--mac', '48', '--ctx', '131072', '--json'); assert.ok(r.stdout, r.stderr); return JSON.parse(r.stdout).usedGB; };
  assert.ok(used('') - used('--prefill-step-size 512') > 9); // 점수 표 12.3 → 3.1 GiB
  assert.equal(json('mlx_lm.generate --model Qwen/Qwen3-0.6B --max-kv-size 4096', '--mac', '16').ctx, 4096);
});

test('Ollama: somebody\'s own upload is not the library model of the same name', () => {
  // openai/gpt-oss-20b는 Ollama에 없는 이름인데 library/gpt-oss:20b의 답을 주었다
  for (const input of ['ollama run openai/gpt-oss-20b', 'https://ollama.com/openai/gpt-oss-20b', 'ollama run someone/qwen3.8:27b']) {
    refused([input, '--gpu', 'RTX 4090'], /on Ollama is somebody's own upload, and we do not know which file it holds/);
  }
  refused(['ollama run someone/gemma4', '--gpu', 'RTX 4090'], /on Ollama is somebody's own upload/); // 이름이 모호하다는 말보다 먼저다
  assert.equal(json('https://ollama.com/library/gpt-oss:20b', '--gpu', 'RTX 4090').quant, 'MXFP4');
  // Docker Hub의 모델도 우리가 모르는 파일이다 — Hugging Face의 같은 이름을 찾아가지 않는다
  for (const input of ['docker model run ai/gemma4', 'docker model run ai/qwen3.8:27B-Q4_K_M']) refused([input, '--gpu', 'RTX 4090'], /on Docker Hub is a build of its own, and we do not know which file it holds/);
});

test('a command that opens GGUF files gets no answer for a repository that has none', () => {
  // Hugging Face가 "Repository is not GGUF"라고 거절하는 명령에 unsloth의 GGUF로 답했다
  for (const input of ['ollama run hf.co/google/gemma-4-E2B-it', 'llama-server -hf google/gemma-4-E2B-it', 'docker model run hf.co/google/gemma-4-E2B-it']) {
    refused([input, '--gpu', 'RTX 4060'], /google\/gemma-4-E2B-it holds the original weights, and this command only opens GGUF files: .*unsloth\/gemma-4-E2B-it-GGUF/);
  }
  // 목록에 없는 원본 저장소는 읽어 본 뒤에 안다
  const original = withRepo('someone/Little-Llama', { // Llama 3.2 1B의 구조
    tags: [], siblings: [{ rfilename: 'model.safetensors', size: 2471645608 }], safetensors: { parameters: { BF16: 1235814400 }, total: 1235814400 },
    config: { architectures: ['LlamaForCausalLM'], model_type: 'llama', num_hidden_layers: 16, hidden_size: 2048, num_attention_heads: 32, num_key_value_heads: 8, head_dim: 64, intermediate_size: 8192, vocab_size: 128256, max_position_embeddings: 131072, tie_word_embeddings: true, torch_dtype: 'bfloat16' },
  });
  assert.equal(original('someone/Little-Llama', '--gpu', 'RTX 4060').stderr, '');
  const served = original('llama-server -hf someone/Little-Llama', '--gpu', 'RTX 4060');
  assert.deepEqual([served.status, served.stdout], [2, '']);
  assert.match(served.stderr, /someone\/Little-Llama holds the original weights, and this command only opens GGUF files/);
  assert.equal(cli('google/gemma-4-E2B-it', '--gpu', 'RTX 4060').status, 0); // 모델을 말한 것
  assert.equal(cli('hf.co/google/gemma-4-E2B-it', '--gpu', 'RTX 4060').status, 0);
});

test('Ollama loads the image encoder and the draft model together with the model, so they count', () => {
  for (const [name, [tag, , size, table, lookup, encoder, draft]] of Object.entries(OLLAMA)) {
    const r = json(`ollama run ${tag}`, '--gpu', 'RTX PRO 6000 Blackwell');
    assert.equal(r.breakdown.paramGB, +((size - table - lookup + encoder + draft) / GIB).toFixed(2), name);
    assert.deepEqual(r.alsoLoaded ?? [], [
      ...(encoder ? [{ what: 'image encoder', sizeGB: +(encoder / GIB).toFixed(2) }] : []), ...(draft ? [{ what: 'draft model', sizeGB: +(draft / GIB).toFixed(2) }] : []),
    ], name);
  }
  // 사진을 주지 않아도 올라간다: 6 GB 카드에 인코더와 초안까지는 들어가지 않는다
  for (const prompt of ['', ' "Describe ./photo.jpg"']) assert.equal(json(`ollama run gemma4:e4b${prompt}`, '--gpu', 'RTX 2060 6GB').exit, 1);
  assert.match(cli('ollama run gemma4:31b', '--mac', '64').stdout, /counted with it: its image encoder \(1\.1 GB\) and its draft model \(0\.5 GB\), which Ollama loads too/);
  // 컴퓨터 메모리를 함께 쓰는 배치에서도 카드에 있다: 26b A4B = 전문가를 옮겨도 인코더 + 초안 1.54 GiB는 남는다
  const split = json('ollama run gemma4:26b', '--gpu', 'RTX 4070', '--system-ram', '64');
  const alone = json('ollama run gemma4:26b', '--gpu', 'RTX 4070', '--system-ram', '64', '--quant', 'Q4_K_M');
  assert.equal(split.offload.cardUsedGB, alone.offload.cardUsedGB);
  assert.ok(split.offload.cardUsedGB <= 12 && split.offload.layersInRam > 0);
  // 이름만 물으면 세지 않고, 그렇다고 말한다
  const named = cli('Gemma 4 31b', '--gpu', 'RTX 4090').stdout;
  assert.match(named, /not counted: its image encoder \(1\.1 GB\)\. llama\.cpp -hf and Ollama load it too; without pictures you can leave it out \(llama-server --no-mmproj\)/);
  assert.doesNotMatch(cli('gpt-oss-20b', '--gpu', 'RTX 4090').stdout, /image encoder/);
  // 그것 없이도 안 들어가면 할 말이 아니다. RAM까지 써서 돌아가면 다시 말한다
  assert.doesNotMatch(cli('Gemma 4 31b', '--gpu', 'RTX 4060').stdout, /image encoder/);
  assert.doesNotMatch(cli('Gemma 4 26b A4B', '--gpu', 'RTX 4060', '--system-ram', '16').stdout, /image encoder/);
  assert.match(cli('Gemma 4 26b A4B', '--gpu', 'RTX 4060', '--system-ram', '64').stdout, /RUNS WITH SYSTEM RAM[^]*not counted: its image encoder/);
});

test('llama.cpp -hf also loads the image encoder of the repository, the one closest in precision', () => {
  const pick = (id, tier) => { const model = modelFromHfRepo({ id, builds: hfBuilds(repos[id], repos[id].config) }); return hfBuildFor(model, tier, gpuDevice(card('RTX 4090'))).encoder; };
  // unsloth의 Qwen3.8-27B: BF16과 F16뿐이면 앞에 있는 것. Muse-Glimmer: Q4 파일에는 Q4_K_M 인코더, Q8_0 파일에는 Q8_0 인코더
  assert.deepEqual(pick('unsloth/Qwen3.8-27B-GGUF', 'Q4_K_M'), { name: 'mmproj-BF16.gguf', bytes: 931146432 });
  assert.equal(pick('unsloth/Muse-Glimmer-1.5-30B-GGUF', 'UD-Q4_K_XL').bytes, 1664293824);
  assert.equal(pick('unsloth/Muse-Glimmer-1.5-30B-GGUF', 'Q8_0').bytes, 2055298080);
  assert.equal(pick('ggml-org/gpt-oss-120b-GGUF'), undefined);

  const run = withRepo('unsloth/Qwen3.8-27B-GGUF');
  const param = (command) => { const r = run(command, '--gpu', 'RTX 4090', '--json'); assert.ok(r.stdout, r.stderr); return JSON.parse(r.stdout); };
  const model = 16_564_259_744 - 715_161_600; // 카드 밖에 두는 입력 단어표를 뺀 파일
  const link = param('hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M');
  assert.deepEqual([link.breakdown.paramGB, link.alsoLoaded, link.notCounted], [+(model / GIB).toFixed(2), undefined, [{ what: 'image encoder', sizeGB: 0.87 }]]);
  for (const command of ['llama-server -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M', 'ollama run hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M', 'docker model run hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M']) {
    const r = param(command);
    assert.deepEqual([r.breakdown.paramGB, r.alsoLoaded, r.notCounted], [+((model + 931146432) / GIB).toFixed(2), [{ what: 'image encoder', sizeGB: 0.87 }], undefined], command);
  }
  for (const off of ['--no-mmproj', '--no-mmproj-offload']) assert.equal(param(`llama-server -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M ${off}`).breakdown.paramGB, +(model / GIB).toFixed(2), off);
  assert.equal(param('llama-bench -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M').breakdown.paramGB, +(model / GIB).toFixed(2)); // 그림을 받지 않는 도구
});

test('a model released in 4-bit stays that size on a Mac too', () => {
  // Inkling 2 Mini는 NVFP4로 출시됐고 mlx-lm은 그 형식을 그대로 올리는데, 16비트 크기(49.2 GB)로 답했다
  const r = json('mlx_lm.generate --model thinkingmachines/Inkling-2-Mini', '--mac', '48');
  assert.deepEqual([r.quant, r.breakdown.paramGB], ['FP4', +(19526019168 / GIB).toFixed(2)]);
  assert.match(cli('mlx_lm.generate --model thinkingmachines/Inkling-2-Mini', '--mac', '48').stdout, /counted: the released weights \(18\.2 GB\)/);
  assert.deepEqual([json('mlx_lm.generate --model openai/gpt-oss-20b', '--mac', '32').breakdown.paramGB, json('mlx_lm.generate --model Qwen/Qwen3.8-27B', '--mac', '128').quant], [+(13761316904 / GIB).toFixed(2), '16-bit']);
});

test('an unknown precision is an error for an Ollama model as well', () => {
  // 4비트로 출시된 모델은 어떤 말을 붙여도 "MXFP4, 들어간다"였다
  for (const quant of ['bogus', 'Q3_K_M']) refused(['ollama run gpt-oss:20b', '--gpu', 'RTX 4090', '--quant', quant], /unknown GGUF tier/);
  assert.equal(json('ollama run gpt-oss:20b', '--gpu', 'RTX 4090', '--quant', 'MXFP4').quant, 'MXFP4');
  assert.equal(json('ollama run gpt-oss:20b', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M').quant, 'MXFP4');
});

test('assertCounted is the one rule every surface asks', () => {
  const one = gpuDevice(card('RTX 4090'));
  const two = combineGpus([card('RTX 4090'), card('RTX 4090')]);
  const code = (text, device, found = null) => { try { assertCounted(readModelInput(text), device, found); return null; } catch (error) { return error.code; } };
  assert.deepEqual([
    code('Qwen 3.8 27B', two), code('ollama run qwen3.8:27b', one), code('vllm serve Qwen/Qwen3.8-27B', one), code('vllm serve Qwen/Qwen3.8-27B -tp 2', two), code('vllm serve Qwen/Qwen3.8-27B', 128),
  ], [null, null, null, null, null]);
  assert.deepEqual([
    code('vllm serve Qwen/Qwen3.8-27B', two), code('ollama run someone/x', one), code('vllm serve Qwen/Qwen3.8-27B --dtype float32', one), code('llama-server -hf Qwen/Qwen3.8-27B', one, row('Qwen 3.8 27B')),
  ], ['other_cards', 'unknown_file', 'uncounted_option', 'no_gguf']);
});

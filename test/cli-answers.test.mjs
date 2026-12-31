// 명령줄 답의 앞뒤가 맞는가: 빠듯한 판정과 최대 문맥 · 카드 + RAM으로 도는 모델의 목록과 영수증 · 읽지 못한 파일을 읽은 것처럼 말하지 않기.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { GPUS, LOCAL_MODELS, gpuDevice, simulateOffload } from '../engine.js';

const CLI = new URL('../bin/fitllm.mjs', import.meta.url).pathname;
const cli = (...args) => spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });
const json = (...args) => { const r = cli(...args, '--json'); return { ...JSON.parse(r.stdout), exit: r.status }; };
const GIB = 1024 ** 3;

test('a tight answer says how far the context can go, instead of a maximum below the context just answered', () => {
  // RTX 4090과 Qwen 3.6 35B-A3B Q4_K_M: 8K에서 빠듯하게 들어가는데 "여유 있는" 최대 문맥은 0이라, 최대 문맥 줄이 아예 없었다
  const tight = json('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4090');
  assert.deepEqual([tight.verdict, tight.exit], ['tight', 0]);
  assert.ok(tight.maxContext < 8192 && tight.maxContextTight >= 8192, JSON.stringify(tight));
  assert.match(cli('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4090').stdout, /max context at this quant: ~39K tokens at most/);
  assert.match(cli('Granite-4.2-30B', '--gpu', 'RTX 4090', '--quant', 'Q5_K_M').stdout, /max context at this quant: ~6K tokens with room to spare, ~11K at most/);
  // 둘이 같으면(모델의 한계) 숫자 하나만 말한다
  const roomy = cli('Llama-3.1-8B-Instruct', '--gpu', 'RTX 5090');
  assert.match(roomy.stdout, /max context at this quant: ~\d+K tokens\n/);
  const top = json('--top', '--gpu', 'RTX 4090');
  for (const f of top.fits) assert.ok(f.maxContextTight >= Math.max(f.maxContext, f.verdict === 'tight' ? 8192 : 0), f.model);
  assert.match(cli('--top', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M').stdout, /Qwen 3\.6 35B-A3B .*△ .*max ctx ~39K tokens at most/);
});

test('a file that does not fit is not followed by a bigger one that does not fit either', () => {
  const out = cli('Qwen 3.8 27B', '--gpu', 'RTX 4060').stdout;
  assert.match(out, /counted: the Q4_K_M file people download most, unsloth\//);
  assert.doesNotMatch(out, /files differ/);
});

test('a tight answer names the smaller file of the same tier that leaves room', () => {
  const s = json('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4090');
  const { repo, sizeGB, usedGB, fits } = s.publicFiles.smallest;
  assert.deepEqual([s.verdict, repo, fits], ['tight', 'ggml-org/Qwen3.6-35B-A3B-GGUF', true]);
  assert.ok(24 - usedGB >= 24 * 0.05);
  const line = cli('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4090').stdout.split('\n').find((l) => l.includes(repo));
  assert.equal(line.trim(), `a smaller Q4_K_M file leaves room: ${repo} is ${sizeGB.toFixed(1)} GB and needs ${usedGB.toFixed(1)} GB here`);
  // 넉넉할 때는 말하지 않고, 작은 파일도 빠듯하면 말하지 않는다
  assert.doesNotMatch(cli('Qwen 3.6 35B-A3B', '--gpu', 'RTX 5090').stdout, /leaves room/);
});

test('--top prints each premise once, under the list, and marks the rows it applies to', () => {
  const out = cli('--top', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M').stdout;
  const rows = json('--top', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M').fits;
  const notes = new Map(out.split('\n').map((l) => l.match(/^  \[(\d+)\] ([a-z0-9-]+): .{40,}/)).filter(Boolean).map((m) => [m[1], m[2]]));
  assert.ok(notes.size >= 4, out);
  for (const { model, structuralAssumptions = [] } of rows) {
    const line = out.split('\n').find((l) => new RegExp(`^ +\\d+\\. ${model.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')} +[\\d.]+B `).test(l));
    const marks = [...line.matchAll(/\[(\d+)\]/g)].map((m) => notes.get(m[1]));
    assert.deepEqual(marks.sort(), structuralAssumptions.map((a) => a.id).sort(), model);
  }
  for (const id of new Set(rows.flatMap((r) => (r.structuralAssumptions || []).map((a) => a.id)))) assert.equal(out.split(id).length - 1, 1, id);
});

test('--top with --system-ram lists what runs with experts in RAM, and says so', () => {
  const alone = json('--top', '--gpu', 'RTX 4060');
  const both = json('--top', '--gpu', 'RTX 4060', '--system-ram', '32');
  const onCard = both.fits.filter((f) => !f.runsWithSystemRam);
  assert.deepEqual(onCard, alone.fits); // 카드에 들어가는 모델의 답은 그대로다
  const names = both.fits.filter((f) => f.runsWithSystemRam);
  assert.ok(names.length >= 10, String(names.length));
  assert.equal(both.systemRamGB, 32);
  const qwen = names.find((f) => f.model === 'Qwen 3.6 35B-A3B');
  assert.equal(qwen.quant, 'Q5_K_M'); // 32 GB에 들어가는 가장 높은 단계 — Q6_K는 전문가만 25.3 GiB라 시스템 몫 10 GB를 더하면 넘친다
  const card = gpuDevice(GPUS.find((g) => g.name === 'RTX 4060'), 'windows-display');
  const plan = simulateOffload(LOCAL_MODELS.find((m) => m.name === qwen.model), card, 8192, { weightBpw: 5.7036, kvBits: 16 }, { systemRamGB: 32 });
  assert.deepEqual([qwen.verdict, qwen.offload.verdict, qwen.offload.cpuMoe, qwen.offload.ramNeededGB], ['no', 'yes', plan.cpuMoe, +plan.ramNeededGB.toFixed(2)]);
  const text = cli('--top', '--gpu', 'RTX 4060', '--system-ram', '32').stdout;
  assert.match(text, /What fits RTX 4060 \(8GB\) \+ 32 GB of RAM @ 8K tokens/);
  assert.match(text, /Qwen 3\.6 35B-A3B +35B +Q5_K_M +✓ [\d.]+\/8 GB \+ [\d.]+\/32 GB of RAM/);
  assert.match(text, /llama\.cpp --n-cpu-moe.*slower/i);
  // 카드 한 장짜리 답이 아니면(맥) 거부하는 것은 그대로다
  assert.equal(cli('--top', '--mac', '64', '--system-ram', '32').status, 2);
});

test('a mistyped option is an error, never an answer to another question', () => {
  // 2.25.0까지 --ctx=262144도 --cxt 262144도 말없이 버리고 8K로 "들어간다"고 답했다
  for (const args of [['--cxt', '262144'], ['--chip', 'M5'], ['--quantt=Q8_0'], ['--n-gpu-layers', '99']]) {
    const r = cli('Qwen 3.8 27B', '--gpu', 'RTX 4090', ...args);
    assert.deepEqual([r.status, r.stdout], [2, ''], args[0]);
    assert.match(r.stderr, new RegExp(`unknown option ${args[0].split('=')[0]}\\b`));
  }
  const spaced = cli('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--ctx', '262144');
  assert.equal(spaced.status, 1);
  assert.deepEqual(cli('Qwen 3.8 27B', '--gpu=RTX 4090', '--ctx=262144').stdout, spaced.stdout);
  assert.match(cli('--version').stdout, /^2\.\d+\.\d+\n$/);
  assert.equal(cli('-h').stdout, cli('--help').stdout);
});

test('an option without its value, or a value that looks like an option, never ends in exit 0', () => {
  // --gpu=--version은 버전만 찍고 0으로 끝나서 CI를 통과시켰고, 값이 빠진 --ctx는 말없이 8K의 답이 됐다
  const card = ['Qwen 3.8 27B', '--gpu', 'RTX 4090'];
  for (const [args, text] of [
    [['DeepSeek-V4-Pro', '--gpu=--version'], /unknown GPU: "--version"/],
    [['DeepSeek-V4-Pro', '--gpu=--help'], /unknown GPU: "--help"/],
    [['DeepSeek-V4-Pro', '--gpu', '--version'], /--gpu needs a value/],
    [['--version', '--gpu', 'RTX 4090', '--json'], /--version stands alone/],
    [['--help', '--gpu', 'RTX 4090', '--json'], /--help stands alone/],
    [['DeepSeek-V4-Pro', '--version'], /--version stands alone/], // 모델을 버리고 버전만 찍은 뒤 0으로 끝났다
    [['DeepSeek-V4-Pro', '--help'], /--help stands alone/], [['DeepSeek-V4-Pro', '--list'], /--list stands alone/], [['--version', '--', 'DeepSeek-V4-Pro'], /--version stands alone/],
    [[...card, '--ctx'], /--ctx needs a value/],
    [[...card, '--quant='], /--quant needs a value/],
    [[...card, '-cxt', '262144'], /unknown option -cxt/],
    [[...card, '-c', '262144'], /unknown option -c\b/],
  ]) {
    const r = cli(...args);
    assert.deepEqual([r.status, r.stdout], [2, ''], args.join(' '));
    assert.match(r.stderr, text, args.join(' '));
  }
  for (const args of [['--help'], ['scan', '--help'], ['measure', '-h']]) assert.equal(cli(...args).stdout, cli('-h').stdout, args.join(' '));
});

test('no part of the question is dropped silently', () => {
  for (const [args, text] of [
    [['Qwen 3.8 27B', '--gpu', 'RTX 4090', '--gpu', 'RTX 5090'], /--gpu is given twice/],
    [['Qwen 3.8 27B', '--gpu', 'RTX 4090', '--mac', '64'], /--gpu and --mac name different hardware/],
    [['Qwen 3.8 27B', '--mac', '64', '--count', '2'], /--count is the number of --gpu cards/],
    [['--top', 'Qwen 3.8 27B', '--gpu', 'RTX 4090'], /leave "Qwen 3\.8 27B" out/],
    [['--top=0', '--gpu', 'RTX 4090'], /--top takes a number/],
    [['Qwen 3.8 27B', '--json=yes', '--gpu', 'RTX 4090'], /--json takes no value/],
    [['scan', 'Qwen 3.8 27B'], /leave "Qwen 3\.8 27B" out/],
    [['scan', '--quant', 'Q8_0'], /--quant is not used here/],
    [['measure', 'DeepSeek-V4-Pro', '--from-ollama', '--gpu=4090', '--quant=garbage'], /leave "DeepSeek-V4-Pro" out/], // 모델도 정밀도도 버리고 0으로 끝났다
    [['measure', '--from-ollama', '--gpu=4090', '--quant=garbage'], /--quant is not used here/],
    [['Qwen 3.8 27B', '--gpu', 'RTX 4090', '--from-ollama'], /--from-ollama is not used here/],
    [['Qwen 3.8 27B', '--gpu', 'RTX 4090', '--measured', '15.3'], /--measured is not used here/],
    [['Llama-3.1-8B-Instruct', 'FP8', '--gpu', 'RTX 4090'], /unknown model: "Llama-3\.1-8B-Instruct FP8"/],
    [['--gpu', 'RTX 4090', '--', '--version'], /unknown model: "--version"/],
  ]) {
    const r = cli(...args);
    assert.deepEqual([r.status, r.stdout], [2, ''], args.join(' '));
    assert.match(r.stderr, text, args.join(' '));
  }
  // 따옴표를 빼먹은 이름과 명령은 한 덩어리로 읽는다
  const quoted = cli('Qwen 3.8 27B', '--gpu', 'RTX 4090').stdout;
  assert.equal(cli('Qwen', '3.8', '27B', '--gpu', 'RTX', '--json').status, 2); // 카드 이름은 따옴표가 있어야 한다
  assert.equal(cli('Qwen', '3.8', '27B', '--gpu', 'RTX 4090').stdout, quoted);
  assert.equal(cli('ollama', 'run', 'gpt-oss:20b', '--gpu', 'RTX 4090').stdout, cli('ollama run gpt-oss:20b', '--gpu', 'RTX 4090').stdout);
  assert.equal(cli('--gpu', 'RTX 4090', '--', 'Qwen 3.8 27B').stdout, quoted);
});

test('scan counts the hardware it is given', () => {
  const scan = (...args) => JSON.parse(cli('scan', '--json', ...args).stdout).device;
  assert.equal(scan('--gpu', 'RX 7900 XTX', '--env', 'linux-headless').memoryGB, 24);
  assert.equal(scan('--mac', '64').memoryGB, 64);
});

test('--env counts what the operating system of the PC keeps for itself', () => {
  const windows = json('Qwen 3.8 27B', '--gpu', 'RTX 4090');
  assert.equal(windows.env, 'windows-display');
  for (const [env, reserve] of [['windows-display', 2], ['linux-display', 1.2], ['linux-headless', 0.6]]) {
    const s = json('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--env', env);
    assert.deepEqual([s.env, s.breakdown.reserveGB], [env, reserve]);
    assert.ok(Math.abs(windows.usedGB - s.usedGB - (2 - reserve)) < 0.011, env);
  }
  assert.match(cli('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--env', 'linux-headless').stdout, /receipt: https:\/\/fitllm\.run\/r\/qwen-3-8-27b-q4_k_m-linux-headless-on-rtx-4090\n/);
  assert.match(cli('Qwen 3.8 27B', '--gpu', 'RTX 4090').stdout, /\/r\/qwen-3-8-27b-q4_k_m-on-rtx-4090\n/);
  // 들어가는 문맥도 그 환경으로 센다
  assert.ok(json('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--env', 'linux-headless').maxContext > windows.maxContext);
  const bad = cli('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--env', 'ubuntu');
  assert.deepEqual([bad.status, bad.stdout], [2, '']);
  assert.match(bad.stderr, /--env must be windows-display, linux-display or linux-headless/);
  for (const args of [['--mac', '64'], ['--gpu', 'DGX Spark 128GB']]) {
    const r = cli('Qwen 3.8 27B', ...args, '--env', 'linux-headless');
    assert.equal(r.status, 2, args[1]);
    assert.match(r.stderr, /--env is for graphics cards with their own memory/);
  }
});

test('an Ollama command is answered for the file Ollama downloads', () => {
  // ollama run glm-4.7-flash는 17.7 GB 파일을 받는데, 가장 많이 받는 unsloth 파일(17.1 GB)로 "빠듯, 들어간다"고 답했다
  const args = ['--gpu', 'RTX 4090', '--ctx', '90112'];
  for (const input of ['ollama run glm-4.7-flash:latest', 'ollama run glm-4.7-flash', 'ollama pull glm-4.7-flash', 'glm-4.7-flash:latest', 'https://ollama.com/library/glm-4.7-flash']) {
    const s = json(input, ...args);
    assert.deepEqual([s.verdict, s.exit, s.quant], ['no', 1, 'Q4_K_M'], input);
    assert.deepEqual([s.publicFiles.counted, s.publicFiles.largest], [{ repo: 'ollama.com/library/glm-4.7-flash:latest', sizeGB: 17.71 }, undefined], input);
  }
  assert.equal(json('GLM-4.7-Flash', ...args).verdict, 'tight');
  // 이름이 같은 더 작은 파일이면 들어간다는 것을 먼저 알려 준다
  assert.match(cli('ollama run glm-4.7-flash', ...args).stdout, /→ The Q4_K_M file from unsloth\/GLM-4\.7-Flash-GGUF takes less memory and fits/);
  const text = cli('ollama run glm-4.7-flash', '--gpu', 'RTX 4090').stdout;
  assert.match(text, /counted: the file Ollama downloads, ollama\.com\/library\/glm-4\.7-flash:latest \(17\.7 GB\)/);
  assert.match(text, /receipt: n\/a — fitllm\.run receipts count the file people download most, not Ollama's/);
  // 꼬리표에 단계가 없으면 Ollama가 정한 단계다: llama3.2:1b는 Q8_0
  const small = json('ollama run llama3.2:1b', '--gpu', 'RTX 4090');
  assert.deepEqual([small.quant, small.publicFiles.counted.repo], ['Q8_0', 'ollama.com/library/llama3.2:1b']);
  // 단계를 정하면 그 단계다. Ollama 파일의 크기를 모르는 단계면 그렇게 말한다
  const q8 = cli('ollama run qwen3.8:27b-q8_0', '--gpu', 'RTX 5090').stdout;
  assert.match(q8, /counted: the Q8_0 file people download most, .*; we do not know the size of Ollama's own/);
  // 우리 단계에 없는 형식은 그 이름 그대로 적는다
  for (const [input, format, repo] of [['ollama run gpt-oss:20b', 'MXFP4', 'gpt-oss:20b'], ['ollama run flint', 'NVFP4', 'flint:latest'], ['ollama run inkling-2-mini', 'IQ4_NL', 'inkling-2-mini:latest']]) {
    const own = json(input, '--gpu', 'RTX 4090');
    assert.deepEqual([own.quant, own.publicFiles.counted.repo], [format, `ollama.com/library/${repo}`]);
  }
  // 맥의 Ollama도 GGUF를 연다 — 8비트 MLX의 답을 주지 않는다
  const mac = json('ollama run gemma4:31b', '--mac', '64');
  assert.deepEqual([mac.quant, mac.publicFiles.counted.repo], ['Q4_K_M', 'ollama.com/library/gemma4:31b']);
  // hf.co 주소는 Hugging Face의 파일이고, 다른 사람이 Ollama에 올린 모델은 우리가 모르는 파일이다
  const other = cli('ollama run someone/qwen3.8:27b', '--gpu', 'RTX 4090');
  assert.deepEqual([other.status, other.stdout], [2, '']);
});

test('a vLLM command is answered for the released weights, all of them on the card', () => {
  // 7.4 GB, "들어간다"고 답했다: GGUF 파일에서 llama.cpp가 카드 밖에 두는 표를 뺐다. vLLM은 16비트 가중치를 통째로 올린다
  const s = json('vllm serve google/gemma-4-E2B-it --max-model-len 65536', '--gpu', 'RTX 4060');
  assert.deepEqual([s.verdict, s.exit, s.quant, s.breakdown.paramGB], ['no', 1, 'FP16', +(10246621918 / GIB).toFixed(2)]); // 공식 저장소의 model.safetensors
  assert.equal(s.publicFiles, undefined);
  const text = cli('vllm serve Qwen/Qwen3.8-27B', '--gpu', 'RTX PRO 6000 Blackwell').stdout;
  assert.match(text, /counted: the released weights \(51\.7 GB\), because that is what this command loads, all of them on the card; for a GGUF file add --quant Q4_K_M/);
  assert.match(text, /receipt: n\/a — fitllm\.run receipts count GGUF files, not the released weights/);
  assert.doesNotMatch(text, /system RAM however many layers/);
  // 전문가 층을 RAM에 두는 배치는 llama.cpp의 것이다
  assert.equal(json('vllm serve openai/gpt-oss-120b', '--gpu', 'RTX 4090', '--system-ram', '128').offload, undefined);
  // 4비트로 출시된 모델은 그 크기다: gpt-oss-120b 65,248,893,184 B
  const fp4 = json('vllm serve openai/gpt-oss-120b', '--gpu', 'RTX 4090');
  assert.deepEqual([fp4.quant, fp4.breakdown.paramGB], ['FP4', +(65248893184 / GIB).toFixed(2)]);
  // 맥의 mlx-lm에 원본 저장소를 주면 16비트 그대로 올린다
  assert.equal(json('mlx_lm.generate --model Qwen/Qwen3.8-27B', '--mac', '64').quant, '16-bit');
  // GGUF 단계를 정하면 종래대로 그 파일이다
  assert.equal(json('vllm serve Qwen/Qwen3.8-27B', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M').publicFiles.counted.repo, 'unsloth/Qwen3.8-27B-GGUF');
});

test('--top names the file of every row in its JSON', () => {
  const top = json('--top', '5', '--gpu', 'RTX 4090');
  assert.equal(top.fits.length, 5);
  for (const f of top.fits) assert.ok(f.publicFiles?.counted.sizeGB > 0 || /DeepSeek/.test(f.model), f.model);
  assert.equal(json('--top', '5', '--mac', '64').fits[0].publicFiles, undefined); // MLX
});

test('an answer without a receipt says why: which part of it the site cannot open yet', () => {
  const why = (...args) => /receipt: n\/a — (.*)/.exec(cli(...args).stdout)?.[1];
  assert.match(why('Qwen 3.8 27B', '--mac', '64', '--quant', 'Q4_K_M'), /^fitllm\.run receipts count Macs with MLX builds, not GGUF files/);
  assert.match(why('Qwen 3.8 27B', '--mac', 'M5 Max 64', '--ctx', '131072'), /^fitllm\.run receipts count a Mac without its chip name/);
});

test('card + RAM: when a larger file of the same name needs a bigger PC, the answer names that file', () => {
  // Laguna S 2.1 Q4_K_M: bartowski 66.8 GB(가장 많이 받는다) · poolside 89.4 GB(마지막 8개 층이 16비트)
  const args = ['Laguna S 2.1', '--gpu', 'RTX 4090'];
  const runs = cli(...args, '--system-ram', '64');
  assert.equal(runs.status, 0);
  assert.match(runs.stdout, /the larger file poolside\/Laguna-S-2\.1-GGUF \(89\.4 GB\) does not run this way: it needs [\d.]+ GB of RAM/);
  assert.match(cli(...args).stdout, /it runs in a PC with 64 GB of system RAM: .*\n +the larger file poolside\/Laguna-S-2\.1-GGUF \(89\.4 GB\) needs a PC with 96 GB/);
  const { largest } = json(...args, '--system-ram', '64').offload;
  assert.deepEqual([largest.repo, largest.sizeGB, largest.verdict, largest.reason], ['poolside/Laguna-S-2.1-GGUF', 89.44, 'no', 'ram']);
  assert.ok(largest.ramNeededGB > 80 && largest.cpuMoe >= 45, JSON.stringify(largest));
  // 더 큰 파일도 같은 PC에서 돌아가면 말하지 않는다 — JSON에는 그 파일의 배치가 있다
  for (const extra of [[], ['--system-ram', '64']]) assert.doesNotMatch(cli('gpt-oss-120b', '--gpu', 'RTX 4090', ...extra).stdout, /the larger file/);
  assert.equal(json('gpt-oss-120b', '--gpu', 'RTX 4090', '--system-ram', '64').offload.largest.verdict, 'yes');
});

test('an answer that needs system RAM does not hand out a receipt that says it does not fit', () => {
  const args = ['Qwen 3.6 35B-A3B', '--gpu', 'RTX 4060'];
  const runs = cli(...args, '--system-ram', '32');
  assert.equal(runs.status, 0);
  assert.doesNotMatch(runs.stdout, /fitllm\.run\/r\//);
  assert.match(runs.stdout, /receipt: n\/a — .*card alone/);
  assert.match(cli(...args).stdout, /receipt: https:\/\/fitllm\.run\/r\//);
  assert.match(cli('Gemma 4 e4b', '--gpu', 'RTX 4060', '--system-ram', '32').stdout, /receipt: https:\/\/fitllm\.run\/r\//); // 카드만으로 들어간다
  assert.deepEqual([json(...args, '--system-ram', '32').runsWithSystemRam, json(...args, '--system-ram', '16').runsWithSystemRam], [true, false]);
  assert.ok(!('runsWithSystemRam' in json(...args)));
  // 카드만으로 들어가면 이 PC에서 도는 것이다. 계산하지 않는 배치(전문가가 없는 모델을 층째 RAM에)는 '안 됨'이 아니라 null
  assert.equal(json('Llama-3.1-8B-Instruct', '--gpu', 'RTX 4090', '--system-ram', '64').runsWithSystemRam, true);
  const dense = ['Llama-3.1-8B-Instruct', '--gpu', 'RTX 3060 8GB', '--quant', 'FP16', '--system-ram', '64'];
  assert.deepEqual([json(...dense).runsWithSystemRam, json(...dense).verdict], [null, 'no']);
  assert.match(cli(...dense).stdout, /system RAM: not calculated for this model/);
});

test('--system-ram stops with exit 2 where it is not calculated, instead of being ignored', () => {
  for (const [args, why] of [[['--gpu', '4090 + 3090'], /one graphics card so far/], [['--gpu', '3090', '--count', '2'], /one graphics card so far/], [['--gpu', 'DGX Spark 128GB'], /one memory/]]) {
    for (const extra of [[], ['--json']]) {
      const r = cli('gpt-oss-120b', ...args, '--system-ram', '64', ...extra);
      assert.deepEqual([r.status, r.stdout], [2, ''], args.join(' '));
      assert.match(r.stderr, why);
    }
  }
});

test('a context longer than the model reads is not answered as if it fit', () => {
  const r = cli('Qwen3-0.6B', '--gpu', 'RTX 4090', '--ctx', '131072');
  assert.deepEqual([r.status, r.stdout], [2, '']);
  assert.match(r.stderr, /--ctx 131072 is more than Qwen3-0\.6B can read \(40960 tokens at most\)/);
  assert.equal(cli('Qwen3-0.6B', '--gpu', 'RTX 4090', '--ctx', '40960').status, 0);
  // 목록에서도 그 문맥을 읽지 못하는 모델은 빼고, 뺐다고 말한다
  const top = json('--top', '--gpu', 'RTX 4090', '--ctx', '131072');
  const limit = (name) => LOCAL_MODELS.find((m) => m.name === name).maxContext;
  assert.ok(top.fits.length > 5 && top.fits.every((f) => limit(f.model) >= 131072));
  assert.deepEqual(top.leftOut.find((m) => m.model === 'Qwen3-0.6B'), { model: 'Qwen3-0.6B', maxContext: 40960 });
  assert.match(cli('--top', '--gpu', 'RTX 4090', '--ctx', '131072').stdout, /left out, because they read fewer than 131K tokens: .*Qwen3-0\.6B \(41K\)/);
  assert.ok(!('leftOut' in json('--top', '--gpu', 'RTX 4090')));
});

test('a pasted command is answered at the context it asks for', () => {
  const command = 'llama-server -m ./models/Llama-3.1-8B-Instruct-Q4_K_M.gguf -c 131072';
  const r = json(command, '--gpu', 'RTX 3060 8GB');
  assert.deepEqual([r.ctx, r.verdict, r.exit], [131072, 'no', 1]);
  assert.equal(json(command, '--gpu', 'RTX 3060 8GB', '--ctx', '131072').exit, 1);
  const clash = cli(command, '--gpu', 'RTX 3060 8GB', '--ctx', '8192');
  assert.deepEqual([clash.status, clash.stdout], [2, '']);
  assert.match(clash.stderr, /asks for 131072 tokens, but you also passed --ctx 8192/);
  const vllm = json('vllm serve Qwen/Qwen3.8-27B', '--gpu', 'RTX 4090');
  assert.deepEqual([vllm.quant, vllm.verdict, vllm.exit], ['FP16', 'no', 1]);
  assert.equal(json('vllm serve Qwen/Qwen3.8-27B', '--mac', '128').quant, '16-bit');
});

// 붙여넣은 MoE GGUF. 층별 크기는 파일 머리글(11~17 MB)에 있고 --system-ram을 줄 때만 읽는다 — 읽지 않은 답은 상한이다.
const pasted = (() => {
  const id = 'ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF';
  const listing = { sha: 'e'.repeat(40), id, tags: ['base_model:quantized:mistralai/NemoChonk-Nano-95B-A7B-Preview'], siblings: [{ rfilename: 'NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf', size: Math.round(49.7 * GIB) }] };
  const stub = `data:text/javascript,${encodeURIComponent(`globalThis.fetch = async (url) => new URL(url).pathname.startsWith('/api/models/') ? Response.json(${JSON.stringify(listing)}) : new Response('', { status: 503 });`)}`;
  return (...args) => spawnSync(process.execPath, ['--import', stub, CLI, id, ...args], { encoding: 'utf8' });
})();

test('a pasted file whose layer sizes were not read is not told that system RAM does not help', () => {
  const alone = pasted('--gpu', 'RTX 4070');
  assert.equal(alone.status, 1, alone.stderr);
  assert.doesNotMatch(alone.stdout, /system RAM does not help/);
  assert.match(alone.stdout, /→ .*--system-ram <GB>/);
  const unread = pasted('--gpu', 'RTX 4070', '--system-ram', '64');
  assert.equal(unread.status, 1, unread.stderr);
  assert.match(unread.stdout, /could not be read, so .*upper bound/);
  assert.doesNotMatch(unread.stdout, /system RAM does not help/);
  const big = pasted('--gpu', 'RTX 4090');
  assert.match(big.stdout, /→ it runs in a PC with 64 GB of system RAM/); // 상한으로도 도는 것은 그대로 말한다
  assert.match(big.stdout, /--system-ram 64/);
  assert.equal(JSON.parse(pasted('--gpu', 'RTX 4090', '--json').stdout).offload.upperBound, true);
  assert.ok(!('upperBound' in json('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4060').offload));
});

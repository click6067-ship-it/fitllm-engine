// 붙여넣은 링크·명령·이름이 다른 모델이나 다른 파일의 답으로 바뀌지 않는다 — 2.26.0 출시 전 교차 검토가 재현한 것들.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import {
  GPUS, LOCAL_MODELS, fileLayers, ggufStructure, gpuDevice, hfBuildFor, hfBuilds, modelArgument, modelFromHfRepo, parseHfRef, readModelInput, resolveGpuByName, resolveLocalModel, simulate,
  ggufArchOf, parseHfConfig, structuralAssumptions,
} from '../engine.js';
import { fetchFileFacts, fetchHfModel } from '../bin/hf-model.mjs';
import { ggufHead } from './fixtures/gguf-head.mjs';

const read = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const { repos } = read('hf-repo-listings-2026-12-31.json');
const { files: described } = read('gguf-self-description-2026-12-31.json');
const GIB = 1024 ** 3;
const card = (name, env) => gpuDevice(GPUS.find((g) => g.name === name), env);
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const code = (want) => (error) => error.code === want;
const valuesOf = ({ block_count, nextn_predict_layers, embedding_length, context_length, ...rest }) => ({
  block_count, ...(nextn_predict_layers && { nextn_predict_layers }), embedding_length, context_length,
  ...(rest['attention.kv_source_layers'] && { 'attention.kv_source_layers': rest['attention.kv_source_layers'] }),
});
const headOf = (model) => { const d = described.find((x) => x.model === model); return ggufHead({ arch: d.arch, values: valuesOf(d) }); };

// 고정한 목록과 머리글만 답하는 가짜 HF. heads: { 저장소: 머리글 } — 없으면 503(파일 서버만 막힌 망)
const fakeHf = ({ extra = {}, heads = {}, index = {} } = {}) => {
  const seen = [];
  const all = { ...repos, ...extra };
  return { seen, fetchImpl: async (url, { headers } = {}) => {
    const path = decodeURIComponent(new URL(url).pathname);
    seen.push(path);
    const [, id, revision] = path.match(/^\/api\/models\/([^/]+\/[^/]+)(?:\/revision\/(.+))?$/) || [];
    if (id) return all[id] && (!revision || revision === all[id].sha) ? Response.json(all[id]) : Response.json({}, { status: revision ? 404 : 401 });
    const [, repo, sha, file] = path.match(/^\/([^/]+\/[^/]+)\/resolve\/([a-f0-9]{40})\/(.+)$/) || [];
    if (!all[repo] || all[repo].sha !== sha) return new Response('', { status: 404 });
    if (file === 'config.json' && all[repo].config) return Response.json(all[repo].config);
    if (file === 'model.safetensors.index.json' && index[repo]) return Response.json(index[repo]);
    if (!/\.gguf$/.test(file)) return new Response('', { status: 404 });
    if (!heads[repo]) return new Response('', { status: 503 });
    const { head, size } = typeof heads[repo] === 'function' ? heads[repo](file) : heads[repo];
    const [from, to] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range).slice(1).map(Number);
    return new Response(head.slice(from, to + 1), { status: 206, headers: { 'content-range': `bytes ${from}-${Math.min(to, size - 1)}/${size}` } });
  } };
};
const load = async (input, hf, opts) => modelFromHfRepo(await fetchHfModel(input, { ...opts, fetchImpl: hf.fetchImpl }));

test("the official FP8 and INT4 repositories answer with their own size, not the original's default file", async () => {
  for (const [id, base, tier, bytes, gpu] of [
    ['zai-org/GLM-5.4-FP8', 'GLM-5.4', 'FP8', 756_945_709_348, 'H200 141GB'], ['tencent/Hy4.1-flash-INT4', 'Hy4.1-flash', 'INT4', 215_391_813_524, 'H200 141GB'],
  ]) {
    assert.notEqual(resolveLocalModel(id).status, 'resolved', id); // 목록의 별칭이 파일 조회보다 먼저 답하지 않는다
    const model = await load(`https://huggingface.co/${id}`, fakeHf());
    assert.deepEqual([model.builds.kind, model.builds.baseId, model.layerCount, Object.entries(model.builds.files).map(([t, f]) => [t, f.bytes])],
      ['safetensors', row(base).aliases[0], row(base).layerCount, [[tier, bytes]]], id);
    const { weightBpw } = hfBuildFor(model, null, card(gpu));
    assert.ok(Math.abs(simulate(model, card(gpu), 8192, { weightBpw, kvBits: 16 }).param - bytes / GIB) < 1e-6, id);
    assert.throws(() => hfBuildFor(model, null, 64), code('card_only'));
  }
  // 원본의 공식 주소와 16비트 판은 모델 자체다 — 네트워크 없이 목록에서 답한다
  for (const id of ['zai-org/GLM-5.4', 'zai-org/GLM-5.4-BF16', 'tencent/Hy4.1-flash']) assert.equal(resolveLocalModel(id).status, 'resolved', id);
  // 목록에 원본이 없는 조직의 양자화 출시본은 종전처럼 보통 모델로 읽는다
  assert.equal(hfBuilds({ id: 'someone/New-30B-FP8', tags: [], siblings: [{ rfilename: 'model.safetensors', size: 30e9 }] }, { quantization_config: { quant_method: 'fp8' }, num_hidden_layers: 2, hidden_size: 2 }), null);
});

test('an earlier release with the same layers keeps its own name', async () => {
  const id = 'tencent/Hy4-flash';
  assert.notEqual(resolveLocalModel(id).status, 'resolved');
  const model = await load(id, fakeHf());
  assert.deepEqual([model.name, model.sourceId, model.layerCount, model.maxContext], ['Hy4-flash', id, row('Hy4.1-flash').layerCount, 1048576]);
  const q = { weightBpw: 4.8944, kvBits: 16 };
  assert.equal(simulate(model, card('H200 141GB'), 8192, q).used, simulate(row('Hy4.1-flash'), card('H200 141GB'), 8192, q).used);
  // 그 출시본에서 만든 GGUF도 구조를 안다
  const gguf = { sha: 'd'.repeat(40), tags: [`base_model:quantized:${id}`], siblings: [{ rfilename: 'Hy4-flash-Q4_K_M.gguf', size: 118e9 }] };
  assert.equal((await load('x/Hy4-flash-GGUF', fakeHf({ extra: { 'x/Hy4-flash-GGUF': gguf } }))).layerCount, row('Hy4.1-flash').layerCount);
});

test('a pasted command: the model that runs, never its draft, tokenizer or adapter', () => {
  const main = 'Qwen/Qwen3.8-27B';
  const small = 'Qwen/Qwen3-0.6B';
  for (const command of [
    `llama-server --hf-repo-draft ${small} -hf ${main}`, `llama-server -hfd ${small} --hf-repo ${main}`, `llama-server --hf-repo-draft=${small} --hf-repo=${main}`,
    `vllm serve --tokenizer ${small} ${main}`, `vllm serve --speculative-model ${small} --model ${main}`, `mlx_lm.server --draft-model ${small} --model ${main}`,
    `vllm serve --enable-prefix-caching ${main}`, `llama-cli -hf ${main} --lora ${small}`, `mlx_lm.generate --adapter-path ${small} --model=${main}`,
  ]) assert.equal(parseHfRef(command)?.id, main, command);
  assert.equal(parseHfRef(`llama-server --hf-repo-draft ${small}`), null); // 본체를 적지 않은 명령
  // 파일을 따로 적은 명령은 그 파일의 단계다
  const ref = parseHfRef('llama-server --hf-repo unsloth/Qwen3.8-27B-GGUF --hf-file Qwen3.8-27B-UD-Q6_K_XL.gguf');
  assert.deepEqual([ref.id, ref.tier, ref.file], ['unsloth/Qwen3.8-27B-GGUF', 'UD-Q6_K_XL', 'Qwen3.8-27B-UD-Q6_K_XL.gguf']);
  // 내려받은 파일을 여는 명령은 파일 이름으로 찾는다
  assert.equal(modelArgument('llama-server -m ./models/Qwen3.8-27B-Q4_K_M.gguf -c 8192'), 'Qwen3.8-27B-Q4_K_M.gguf');
  assert.deepEqual([readModelInput('llama-server -m /srv/Qwen3.8-27B-Q4_K_M.gguf').name, readModelInput('llama-server -m /srv/Qwen3.8-27B-Q4_K_M.gguf').tier], ['Qwen3.8-27B', 'Q4_K_M']);
});

test('a link to a helper file or to another revision is not answered with the main files', async () => {
  const G = 'unsloth/Qwen3.8-27B-GGUF';
  for (const url of ['thinkingmachines/Inkling-2-Mini/blob/main/mtp.safetensors', 'google/gemma-4-31B-it/resolve/main/assistant/model.safetensors', 'x/y/blob/main/adapter_model.safetensors']) {
    const input = readModelInput(`https://huggingface.co/${url}`);
    assert.notEqual(resolveLocalModel(input.name).status, 'resolved', url);
    await assert.rejects(fetchHfModel(`https://huggingface.co/${url}`, fakeHf()), code('not_main_file'), url);
  }
  assert.equal(resolveLocalModel(readModelInput('https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/model-00001-of-00012.safetensors').name).status, 'resolved'); // 본체의 조각
  // 커밋을 적은 링크는 그 커밋의 파일로 답한다
  const sha = repos[G].sha;
  const hf = fakeHf({ heads: { [G]: headOf('Qwen 3.8 27B') } });
  assert.equal(parseHfRef(`https://huggingface.co/${G}/tree/${sha}`).revision, sha);
  await load(`https://huggingface.co/${G}/blob/${sha}/Qwen3.8-27B-UD-Q4_K_M.gguf`, hf);
  assert.equal(hf.seen[0], `/api/models/${G}/revision/${sha}`);
  await assert.rejects(fetchHfModel(`https://huggingface.co/${G}/blob/${'0'.repeat(40)}/Qwen3.8-27B-UD-Q4_K_M.gguf`, fakeHf()), /not found/);
  assert.equal(parseHfRef(`https://huggingface.co/${G}/tree/refs%2Fpr%2F3`).revision, 'refs/pr/3');
  assert.equal('revision' in parseHfRef(`https://huggingface.co/${G}/tree/main`), false);
  // 단계 이름의 폴더를 연 링크는 그 단계다
  assert.equal(parseHfRef('https://huggingface.co/unsloth/GLM-5.2-GGUF/tree/main/UD-Q2_K_XL').tier, 'UD-Q2_K_XL');
});

test('a repository that lacks some of its files is refused, not counted smaller', async () => {
  const id = 'Qwen/Qwen3.8-27B-FP8';
  const names = repos[id].siblings.filter((s) => s.rfilename.endsWith('.safetensors')).map((s) => s.rfilename);
  const index = { [id]: { weight_map: Object.fromEntries(names.map((n, i) => [`t${i}`, n])) } };
  const siblings = [...repos[id].siblings.filter((s) => s.rfilename !== 'model.safetensors.index.json'), { rfilename: 'model.safetensors.index.json', size: 90000 }];
  const whole = await load(id, fakeHf({ index, extra: { [id]: { ...repos[id], siblings } } }));
  assert.equal(whole.builds.files.FP8.bytes, repos[id].siblings.filter((s) => s.rfilename.endsWith('.safetensors')).reduce((a, s) => a + s.size, 0));
  const missing = { ...repos[id], siblings: siblings.filter((s) => s.rfilename !== names[0]) };
  await assert.rejects(fetchHfModel(id, fakeHf({ index, extra: { [id]: missing } })), code('incomplete'));
  // 이름은 있는데 크기가 적히지 않은 조각도 빼고 세지 않는다
  const unsized = { ...repos[id], siblings: siblings.map((s) => (s.rfilename === names[0] ? { rfilename: s.rfilename } : s)) };
  await assert.rejects(fetchHfModel(id, fakeHf({ index, extra: { [id]: unsized } })), code('incomplete'));
  // 다른 폴더의 조각을 한 벌로 세지 않는다
  const part = (rfilename, size) => ({ rfilename, size });
  const of = (list) => hfBuilds({ id: 'x/Qwen3.8-27B-GGUF', tags: ['base_model:quantized:Qwen/Qwen3.8-27B'], siblings: list }, null).files;
  assert.deepEqual(of([part('v1/Qwen3.8-27B-Q4_K_M-00001-of-00002.gguf', 8e9), part('v2/Qwen3.8-27B-Q4_K_M-00002-of-00002.gguf', 8e9)]), {});
  assert.deepEqual(Object.values(of([1, 2].flatMap((v) => [1, 2].map((n) => part(`v${v}/Qwen3.8-27B-Q4_K_M-0000${n}-of-00002.gguf`, 8e9 + v))))).map((f) => [f.bytes, f.names.map((n) => n.slice(0, 2))]), [[2 * (8e9 + 2), ['v2', 'v2']]]);
});

test("every public file read describes the same layers as the catalog row it was made from", () => {
  assert.ok(described.length >= 50);
  for (const d of described) {
    const m = row(d.model) || row('Hy4.1-flash'); // Hy4-flash = 같은 구조의 앞 출시본
    const { head } = ggufHead({ arch: d.arch, values: valuesOf(d) });
    const own = ggufStructure(head.subarray(0, 65536));
    assert.deepEqual([own.arch, own.hidden, own.context], [d.arch, d.embedding_length, d.context_length], d.repo);
    assert.ok(own.layers.includes(fileLayers(m)), `${d.repo} ${own.layers}`); // 초안 층(MTP)을 넣어 세는 파일과 빼고 세는 파일이 있다
    assert.equal(own.hidden, m.hiddenSize ?? m.ggufFileSource.config.hidden_size, d.repo);
    assert.equal(ggufArchOf(m), d.arch, d.repo); // 파일이 적은 구조 이름도 그 행의 것이다
    assert.ok(d.scalarsEnd < 16384, d.repo); // 앞 64 KiB면 넉넉하다
  }
  assert.equal(ggufStructure(new TextEncoder().encode('<!doctype html><title>Sign in</title>')), null);
  // 긴 배열이 토크나이저보다 먼저 오는 파일(AngelSlim/Hy4-flash-GGUF: 낱말 번호표 483 KB)도 앞부분만으로 읽는다
  const d = described.find((x) => x.model === 'Hy4-flash');
  const { head } = ggufHead({ arch: d.arch, values: { ...valuesOf(d), token_map: Array(120832).fill(1) } });
  assert.deepEqual(ggufStructure(head.subarray(0, 65536)), { arch: d.arch, layers: [42], drafts: null, hidden: 3072, context: 1048576, lacks: [], complete: false });
  assert.equal(ggufStructure(head.subarray(0, 40)), null); // 구조 이름까지 못 읽었으면 못 읽은 것이다
});

test('values that a publisher moved behind the tokenizer, or left out, do not refuse a good file', async () => {
  // ISTA-DASLab(내려받기 838만): 층 수를 고쳐 적어 토크나이저 뒤로 갔다 · Tiel-Coder(243만): 초안 층을 넣어 41층이라고 적고 몇 층이 초안인지는 뒤에 적었다
  const id = 'unsloth/Qwen4-35B-A3B-GGUF';
  const { block_count: _, ...rest } = valuesOf(described.find((x) => x.model === 'Qwen4-35B-A3B'));
  const from = (values, tokens = 9000) => fakeHf({ heads: { [id]: ggufHead({ arch: 'qwen4exp', values, tokens }) } });
  assert.equal((await load(id, from({ context_length: 1048576, embedding_length: 2048 }))).layerCount, 40);
  assert.equal((await load(id, from({ ...rest, block_count: 41, nextn_predict_layers: undefined }))).layerCount, 40);
  await assert.rejects(load(id, from({ context_length: 1048576, embedding_length: 4096 })), code('base_mismatch'));
  await assert.rejects(load(id, from({ ...rest, block_count: 39 })), code('base_mismatch'));
});

test('a draft model kept in the same repository is not picked as the model', () => {
  // peasantsmith/GLM-5.3-Flash-Maya-GGUF(내려받기 249만): 본체 옆에 DFlash2/ 폴더의 1.2B 초안이 Q4_K_M 이름으로 있다
  const file = (rfilename, size) => ({ rfilename, size });
  const { files } = hfBuilds({ id: 'peasantsmith/GLM-5.3-Flash-Maya-GGUF', tags: ['base_model:quantized:zai-org/GLM-5.3-Flash'], siblings: [
    file('DFlash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf', 1.1e9), file('GLM-5.3-Flash-Maya-Q3_K_M-00001-of-00002.gguf', 9e10), file('GLM-5.3-Flash-Maya-Q3_K_M-00002-of-00002.gguf', 6e10),
  ] }, null);
  assert.deepEqual(Object.keys(files), ['Q3_K_M']);
});

test("a wrong base_model label is caught by the file's own header", async () => {
  const id = 'unsloth/Qwen3.8-27B-GGUF';
  const heads = { [id]: headOf('Qwen 3.8 27B') };
  const right = await load(id, fakeHf({ heads }));
  assert.equal(right.layerCount, 64);
  const premises = (m) => structuralAssumptions(m, card('RTX 4000 Ada')).map((p) => p.id);
  assert.ok(!premises(right).includes('file-header-unread'));
  const relabeled = { ...repos[id], tags: ['base_model:quantized:zai-org/GLM-4.7-Flash'] };
  await assert.rejects(load(id, fakeHf({ heads, extra: { [id]: relabeled } })), code('base_mismatch'));
  // 머리글을 못 읽으면 답은 하되, 맞춰 보지 못했다고 적는다
  const blind = await load(id, fakeHf());
  assert.ok(premises(blind).includes('file-header-unread'));
  assert.equal(simulate(blind, card('RTX 4090'), 8192, { weightBpw: 4.8944, kvBits: 16 }).used, simulate(right, card('RTX 4090'), 8192, { weightBpw: 4.8944, kvBits: 16 }).used);
});

test("the file's own context limit is used", async () => {
  const id = 'unsloth/Qwen3.8-27B-GGUF';
  const d = described.find((x) => x.model === 'Qwen 3.8 27B');
  const model = await load(id, fakeHf({ heads: { [id]: ggufHead({ arch: d.arch, values: { ...valuesOf(d), context_length: 32768 } }) } }));
  assert.equal(model.maxContext, 32768);
});

test('files made for another program are refused: llama.cpp stops at a missing key, and a custom container has no layer list', async () => {
  // Solstice-AI/DeepSeek-V4.1-Flash-GGUF: llama.cpp b13845 "array key not found in model: deepseek41.attention.kv_source_layers"
  const id = 'Solstice-AI/DeepSeek-V4.1-Flash-GGUF';
  const listing = { sha: 'e'.repeat(40), tags: ['base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1017'], siblings: [{ rfilename: 'DeepSeek-V4.1-Flash-Q4_K_M.gguf', size: 444_737_572_416 }] };
  const [old, official] = ['Solstice-AI/', 'unsloth/'].map((who) => described.find((x) => x.arch === 'deepseek41' && x.repo.startsWith(who)));
  const from = (d) => fakeHf({ extra: { [id]: listing }, heads: { [id]: ggufHead({ arch: d.arch, values: valuesOf(d), tokens: 60000 }) } }); // 토크나이저 뒤까지 읽어 봐야 없다고 말할 수 있다
  await assert.rejects(load(id, from(old)), (error) => error.code === 'other_runtime' && /deepseek41\.attention\.kv_source_layers/.test(error.message));
  assert.equal((await load(id, from(official))).layerCount, 40);
  // 앞부분에는 없고 나머지를 읽지 못했으면 '없다'고 할 수 없다 — 맞춰 보지 못했다고 적는다
  const cut = from(old);
  const half = { fetchImpl: (url, options) => { const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(options?.headers?.Range || '') || []; return b - a >= 65536 ? new Response('', { status: 503 }) : cut.fetchImpl(url, options); } };
  assert.ok(structuralAssumptions(await load(id, half), card('RTX 4090')).some((p) => p.id === 'file-header-unread'));
  // Baekpica/GLM-5.4-VQ-GGUF: 자기 프로그램용 — 층 수도 폭도 llama.cpp의 자리에 없다
  const vq = 'Baekpica/GLM-5.4-VQ-GGUF';
  const custom = { sha: 'f'.repeat(40), tags: ['base_model:quantized:zai-org/GLM-5.4'], siblings: [{ rfilename: 'GLM-5.4-VQ-Q4_K_M.gguf', size: 440e9 }] };
  await assert.rejects(load(vq, fakeHf({ extra: { [vq]: custom }, heads: { [vq]: ggufHead({ arch: 'glm54_vq', values: { version: 1 } }) } })), code('other_runtime'));
});

test('sizes read from the file: the lookup table, and the split between card and RAM; a failed read is said', async () => {
  const id = 'unsloth/Qwen4-35B-A3B-GGUF';
  const revision = repos[id].sha;
  const tier = 'UD-Q4_K_XL';
  const table = 11_520_258_048;
  const total = repos[id].siblings.filter((s) => s.rfilename.includes(tier)).reduce((a, s) => a + s.size, 0);
  const experts = 16e9;
  const layer = experts / 40 / 3;
  const second = ggufHead({ tensors: [['per_layer_token_embd.weight', [128, 160003584], 20, table], ['token_embd.weight', [2048, 248320], 8, 540344320], ['output.weight', [2048, 248320], 8, 540344320],
    ...Array.from({ length: 40 }, (_, i) => ['up', 'gate', 'down'].map((n) => [`blk.${i}.ffn_${n}_exps.weight`, [512, 2048, 256], 12, layer])).flat(),
    ...Array.from({ length: 40 }, (_, i) => [`blk.${i}.attn_q.weight`, [2048, 4096], 8, 8912896])] });
  const first = headOf('Qwen4-35B-A3B');
  const heads = { [id]: (file) => (/00002-of/.test(file) ? { ...second, size: total - first.size } : first) };
  const facts = async (hf, want) => { const model = await load(id, hf); await fetchFileFacts(model, tier, card('RTX 4060'), { revision, fetchImpl: hf.fetchImpl, ...want }); return model; };
  const model = await facts(fakeHf({ heads }), { split: true });
  assert.equal(model.builds.files[tier].tableBytes, table);
  const [others, largest, embedding, [layerBytes, n]] = model.builds.files[tier].ramSplit;
  assert.ok(Math.abs(layerBytes * n - experts) < 32 * 120 && n === 40 && largest >= layer && embedding === 540344320 && others >= 540344320 + 40 * 8912896, JSON.stringify(model.builds.files[tier]));
  const unread = (m, device, weightBpw) => (simulate(m, device, 8192, { weightBpw, kvBits: 16 }).structuralAssumptions || []).some((p) => p.id === 'table-size-unread');
  assert.equal(unread(model, card('RTX 4060'), hfBuildFor(model, tier, card('RTX 4060')).weightBpw), false);
  // 파일 서버가 막힌 망: 우리가 읽어 둔 파일이면 그 표 크기를 쓰고, 아니면 목록에 있는 다른 배포자의 표 크기로 답하고 그렇게 적는다
  const blind = fakeHf();
  for (const [other, says] of [['lmstudio-community/Qwen4-35B-A3B-GGUF', true], ['ggml-org/Qwen4-35B-A3B-GGUF', false], ['unsloth/gemma-4-E2B-it-GGUF', false]]) {
    const pasted = await load(other, blind);
    const { tier: q4, weightBpw } = hfBuildFor(pasted, null, card('RTX 4090'));
    await fetchFileFacts(pasted, q4, card('RTX 4090'), { revision: repos[other].sha, fetchImpl: blind.fetchImpl });
    assert.equal(unread(pasted, card('RTX 4090'), weightBpw), says, other);
  }
});

test('laptop cards in other languages, unknown words, and names sold with more than one memory size', () => {
  const name = (q) => { const r = resolveGpuByName(q); return r.status === 'resolved' ? r.canonicalName : r.status; };
  for (const q of ['RTX 4090 노트북', 'RTX4090노트북', 'RTX 4090 랩탑', 'RTX 4090 랩톱', 'RTX 4090 ノートPC', 'RTX 4090 モバイル', 'RTX 4090 笔记本', 'RTX 4090 筆電', 'ноутбук RTX 4090']) assert.equal(name(q), 'RTX 4090 Laptop', q);
  for (const q of ['지포스 RTX 4090', '엔비디아 지포스 RTX 4090 그래픽카드', 'RTX 4090 데스크탑', '라데온 RX 7900 XTX']) assert.match(name(q), /^(RTX 4090|RX 7900 XTX)$/, q);
  for (const q of ['RTX 4090 중고', 'RTX 4090 개조', 'RTX 4090 移动工作站', 'RTX 4090 ®노트']) assert.notEqual(name(q), 'RTX 4090', q); // 모르는 말은 버리지 않는다
  assert.equal(name('RTX™ 4090'), 'RTX 4090');
  for (const [q, full] of [['RX 580', 'RX 580 8GB'], ['Tesla P100-PCIE', 'Tesla P100 16GB']]) {
    assert.notEqual(resolveGpuByName(q).status, 'resolved', q); // 4GB · 12GB짜리도 같은 이름으로 팔렸다
    assert.ok(resolveGpuByName(q).candidates.some((c) => c.name === full), q);
    assert.equal(name(full), full);
  }
  assert.equal(name('Tesla P100-PCIE-16GB'), 'Tesla P100 16GB');
});

test('CLI: what the reviewers ran', () => {
  const fixture = (name) => JSON.stringify(new URL(`./fixtures/${name}`, import.meta.url).pathname);
  const stub = `data:text/javascript,${encodeURIComponent(`
    import { readFileSync } from 'node:fs';
    const { repos } = JSON.parse(readFileSync(${fixture('hf-repo-listings-2026-12-31.json')}, 'utf8'));
    globalThis.fetch = async (url) => {
      const path = decodeURIComponent(new URL(url).pathname);
      if (path.startsWith('/api/models/')) { const repo = repos[path.slice(12)]; return new Response(JSON.stringify(repo || {}), { status: repo ? 200 : 404 }); }
      const [, id, name] = path.match(/^\\/([^/]+\\/[^/]+)\\/resolve\\/[a-f0-9]{40}\\/(.+)$/) || [];
      return name === 'config.json' && repos[id]?.config ? new Response(JSON.stringify(repos[id].config)) : new Response('', { status: 503 });
    };`)}`;
  const run = (...args) => spawnSync(process.execPath, ['--import', stub, new URL('../bin/fitllm.mjs', import.meta.url).pathname, ...args], { encoding: 'utf8' });
  const fp8 = run('https://huggingface.co/zai-org/GLM-5.4-FP8', '--gpu', 'H200 141GB', '--count', '4');
  assert.equal(fp8.status, 1, fp8.stderr);
  assert.match(fp8.stdout, /WON'T FIT — GLM-5\.4-FP8 .*@ FP8/);
  const helper = run('https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/mtp.safetensors', '--gpu', 'RTX 5090');
  assert.deepEqual([helper.status, /mtp\.safetensors is not the model itself/.test(helper.stderr)], [2, true], helper.stderr);
  const laptop = run('Gemma 4 26b A4B', '--gpu', 'RTX 4090 노트북');
  assert.deepEqual([laptop.status, /RTX 4090 Laptop \(16GB\)/.test(laptop.stdout)], [1, true]);
  assert.equal(run('Llama-3.1-8B-Instruct', '--gpu', 'RX 580').status, 2);
  const blind = run('lmstudio-community/Qwen4-35B-A3B-GGUF', '--gpu', 'RTX 5090');
  assert.equal(blind.status, 0, blind.stderr);
  assert.match(blind.stdout, /premise \[table-size-unread\]/);
  assert.match(blind.stdout, /premise \[file-header-unread\]/);
  assert.match(blind.stdout, /receipt: n\/a — fitllm\.run receipts are for models on our list, not for a pasted repository/);
});

test("a wrong base_model label is caught even when layers and width happen to match", async () => {
  // Qwen3-1.7B와 Aion-1.0-Instruct-2.3B는 28층 · 폭 2,048 · 헤드가 같지만 Aion은 21층이 슬라이딩 창이라 캐시가 훨씬 작다
  const id = 'x/Qwen3-1.7B-GGUF';
  const listing = (base, name = 'Qwen3-1.7B-Q4_K_M.gguf', size = 1.35e9) => ({ sha: 'a'.repeat(40), tags: [`base_model:quantized:${base}`], siblings: [{ rfilename: name, size }] });
  const heads = { [id]: headOf('Qwen3-1.7B') };
  assert.equal((await load(id, fakeHf({ heads, extra: { [id]: listing('Qwen/Qwen3-1.7B') } }))).layerCount, 28);
  await assert.rejects(load(id, fakeHf({ heads, extra: { [id]: listing('microsoft/Aion-1.0-Instruct-2.3B') } })), (e) => e.code === 'base_mismatch' && /qwen3/.test(e.message));
  // 초안 층이 없다고 적은 파일의 층 수는 그대로 그 모델의 층 수다 — 3층을 더 봐주지 않는다
  const longer = 'x/Llama-3.2-3B-31L-GGUF';
  const from = (values) => fakeHf({ heads: { [longer]: ggufHead({ arch: 'llama', values: { embedding_length: 3072, context_length: 131072, ...values } }) }, extra: { [longer]: listing('meta-llama/Llama-3.2-3B-Instruct', 'Llama-3.2-3B-31L-Q4_K_M.gguf', 2.1e9) } });
  assert.equal((await load(longer, from({ block_count: 28, nextn_predict_layers: 0 }))).layerCount, 28);
  await assert.rejects(load(longer, from({ block_count: 31, nextn_predict_layers: 0 })), code('base_mismatch'));
});

test('a file named -MTP that holds the whole model is the model; the small draft next to it is not', async () => {
  // Davd-b01/BigBang-Aquila-35B-GGUF: 본체에 초안 층을 넣은 파일(22 GB)과 따로 뗀 초안(2 GB)이 함께 있다
  const metadata = { id: 'Davd-b01/BigBang-Aquila-35B-GGUF', sha: '3d878fd9876b6bdf45a2c629f79d99944ff724d5', tags: ['base_model:quantized:Davd-b01/BigBang-Aquila-35B-Merged-Abliterated'], siblings: [
    ['BigBang-Aquila-35B-APEX-IQ-MTP.gguf', 23717359008], ['BigBang-Aquila-35B-APEX-IQ.gguf', 22819401856], ['BigBang-Aquila-35B-BF16.gguf', 69376637248], ['BigBang-Aquila-35B-MTP-draft.gguf', 2045188512],
    ['BigBang-Aquila-35B-Q4_K_M-MTP.gguf', 22064715168], ['BigBang-Aquila-35B-Q4_K_M.gguf', 21166758016], ['BigBang-Aquila-35B.imatrix', 192223904]].map(([rfilename, size]) => ({ rfilename, size })) };
  const files = (file) => hfBuilds(metadata, null, { gguf: true, file }).files;
  assert.deepEqual(files('BigBang-Aquila-35B-Q4_K_M-MTP.gguf').Q4_K_M, { bytes: 22064715168, names: ['BigBang-Aquila-35B-Q4_K_M-MTP.gguf'] });
  assert.deepEqual(files(null).Q4_K_M.names, ['BigBang-Aquila-35B-Q4_K_M.gguf']); // 저장소만 물으면 그대로 본체
  assert.ok(!Object.values(files('BigBang-Aquila-35B-MTP-draft.gguf')).some((f) => f.names.some((n) => /draft/.test(n))));
  assert.ok(!Object.values(files(null)).some((f) => f.names.some((n) => /draft/.test(n))));
});

test('an earlier release is only answered with the row whose layers it really has', () => {
  const { config, safetensors } = repos['tencent/Hy4-flash'];
  const evidence = { revision: repos['tencent/Hy4-flash'].sha, safetensorsParameters: safetensors.parameters, safetensorsTotal: safetensors.total };
  assert.equal(parseHfConfig('tencent/Hy4-flash', config, null, evidence).layerCount, 42);
  for (const other of [{ num_hidden_layers: 84 }, { sliding_window: 4096 }, { kv_lora_rank: null }]) {
    assert.throws(() => parseHfConfig('tencent/Hy4-flash', { ...config, text_config: { ...config.text_config, ...other } }, null, evidence), code('base_mismatch'), JSON.stringify(other));
  }
});

// 명령에 적힌 조건도 질문의 일부다
test('a pasted command keeps its context length, and vLLM means the weights as released', () => {
  const read = (text) => { const { name, tier, ctx, released } = readModelInput(text); return [name, released ? 'as released' : tier, ctx ?? null]; };
  assert.deepEqual(read('llama-server -m ./models/Llama-3.1-8B-Instruct-Q4_K_M.gguf -c 131072'), ['Llama-3.1-8B-Instruct', 'Q4_K_M', 131072]);
  assert.deepEqual(read('llama-cli -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M --ctx-size=32768'), ['unsloth/Qwen3.8-27B-GGUF', 'Q4_K_M', 32768]);
  assert.deepEqual(read('llama-server -hf unsloth/Qwen3.8-27B-GGUF -c 0'), ['unsloth/Qwen3.8-27B-GGUF', null, null]); // 0 = 모델이 정한 대로
  assert.deepEqual(read('vllm serve Qwen/Qwen3.8-27B --max-model-len 32K'), ['Qwen/Qwen3.8-27B', 'as released', 32768]);
  assert.deepEqual(read('vllm serve Qwen/Qwen3.8-27B --max-model-len auto'), ['Qwen/Qwen3.8-27B', 'as released', null]);
  assert.deepEqual(read('vllm serve Qwen/Qwen3.8-27B-FP8'), ['Qwen/Qwen3.8-27B-FP8', 'as released', null]); // 그 저장소의 파일 크기로 답한다
  assert.deepEqual(read('Qwen/Qwen3.8-27B'), ['Qwen/Qwen3.8-27B', null, null]);
  assert.deepEqual(read('https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/model-00001-of-00018.safetensors'), ['Qwen/Qwen3.8-27B', 'as released', null]); // 원본 가중치 파일을 연 링크
  assert.deepEqual(read('https://huggingface.co/Qwen/Qwen3.8-27B/tree/main'), ['Qwen/Qwen3.8-27B', null, null]);
});

test('a repository without a config.json says what it holds instead of calling itself gated', async () => {
  // https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata (2026-12-31, 3.1M downloads): 가중치는 .strata, GGUF는 낱말 표뿐이다
  const strata = { id: 'strata-engine/Qwen4-35B-A3B-Strata', sha: 'c'.repeat(40), tags: ['gguf', 'strata', 'base_model:quantized:Qwen/Qwen4-35B-A3B'], siblings: [
    ['Qwen4-35B-A3B-Ultra.strata', 28078309376], ['Qwen4-35B-A3B-Balanced.strata', 22636199936], ['Qwen4-35B-A3B-PLE-Q8_0.gguf', 21760423792], ['Qwen4-35B-A3B-PLE-Q4.gguf', 11520226288],
    ['Qwen4-35B-A3B-Vision.strata', 893190144], ['README.md', 9000]].map(([rfilename, size]) => ({ rfilename, size })) };
  await assert.rejects(fetchHfModel(strata.id, fakeHf({ extra: { [strata.id]: strata } })), (e) => e.code === 'other_runtime'
    && e.message === 'strata-engine/Qwen4-35B-A3B-Strata holds .strata files, made for another program, so their memory is not calculated here — ask for the original model Qwen/Qwen4-35B-A3B');
  // 그림·소리 모델과 어댑터처럼 safetensors는 있는데 config.json이 없는 저장소
  const adapter = { id: 'x/lora', sha: 'c'.repeat(40), tags: [], siblings: [{ rfilename: 'adapter_model.safetensors', size: 3e8 }, { rfilename: 'adapter_config.json', size: 900 }] };
  await assert.rejects(fetchHfModel(adapter.id, fakeHf({ extra: { [adapter.id]: adapter } })), (e) => e.code === 'no_config' && /x\/lora has no config\.json/.test(e.message));
  // 저장소 자체를 읽지 못한 것은 종전처럼 — 부르는 쪽이 이유를 가를 수 있게 상태 코드를 싣는다
  await assert.rejects(fetchHfModel('x/private', { fetchImpl: async () => new Response('', { status: 401 }) }), (e) => !e.code && e.status === 401 && /model metadata is gated, private, or not found/.test(e.message));
  await assert.rejects(fetchHfModel('x/busy', { fetchImpl: async () => new Response('', { status: 429 }) }), (e) => e.status === 429 && /limiting requests/.test(e.message));
});

// 텐서 목록이 카탈로그 행과 정확히 같은 체크포인트(공식 저장소 · 미러 · 파인튜닝)는 그 행의 공개 GGUF 크기로 센다 — 하나라도 다르면 물려받지 않는다.
// 어느 파일로 세는지는 public-files.test.mjs가, 출시 4비트 전문가 행(gpt-oss · DeepSeek-V4)은 native-fp4.test.mjs가 맡는다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcParamMemory, gpuDevice, parseHfConfig } from '../engine.js';

const GIB = 1024 ** 3;
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const tier = (t) => GPU_QUANTS.find((q) => q.tier === t).bpw;
const weightBytes = (model, bits, device) => calcParamMemory(model, bits, device).totalGB * GIB;
const SPARK = gpuDevice(GPUS.find((g) => g.name === 'DGX Spark 128GB')); // 통합 메모리 — 표를 빼지 않고 12% 몫도 없다: calcParamMemory = 파일 바이트 그대로
const config = (file) => JSON.parse(readFileSync(new URL(`./fixtures/${file}.config.json`, import.meta.url), 'utf8'));
const parse = (id, cfg, n) => parseHfConfig(id, cfg, n * 2, { revision: 'f'.repeat(40), safetensorsParameters: { BF16: n }, safetensorsTotal: n });
const params = (name) => byName(name).ggufFileSource.parameters.BF16;

test('파일 크기는 GGUF 단계의 사실이다 — 맥의 4 · 8 · 16비트와 표에 없는 비트는 파라미터 수 × 비트', () => {
  const m = byName('Qwen3-0.6B');
  for (const bits of [4, 8, 16]) assert.equal(calcParamMemory(m, bits, appleDevice(16)).totalGB, (m.totalParams * 1e9 * (bits / 8)) / GIB);
  assert.equal(weightBytes(m, 8.5, SPARK), m.totalParams * 1e9 * (8.5 / 8)); // Q8_0 단계 bpw(8.5008)와 다르다
  assert.equal(weightBytes(m, tier('Q8_0'), SPARK), m.ggufFiles.Q8_0.counted[1]);
});

test('파일 크기가 있는 행은 그 파일이 나온 텐서 목록을 갖는다. 목록이 같은 행은 네 쌍뿐이다', () => {
  const rows = LOCAL_MODELS.filter((m) => m.ggufFiles);
  for (const m of rows) assert.ok(m.ggufFileSource && Object.keys(m.ggufFileSource.parameters).length && Object.keys(m.ggufFileSource.config).length, m.name);
  const key = (m) => JSON.stringify(m.ggufFileSource);
  const pairs = rows.flatMap((a, i) => rows.slice(i + 1).filter((b) => key(a) === key(b)).map((b) => `${a.name} · ${b.name}`));
  assert.deepEqual(pairs, ['Qwen 3.6 27B · Qwen 3.8 27B', 'Spark-X2.5-4B · Spark-X2.6-4B', 'Flint · Flint v1.1']);
});

test('공식 저장소를 붙여넣으면 이름으로 물은 것과 같은 파일로 센다 — 저장소 이름까지', () => {
  for (const [file, name] of [['Qwen__Qwen3-0.6B', 'Qwen3-0.6B'], ['Qwen__Qwen3.6-27B', 'Qwen 3.6 27B']]) {
    const m = parse(byName(name).aliases[0], config(file), params(name));
    assert.deepEqual(m.ggufFiles, byName(name).ggufFiles, name);
    assert.notEqual(m.ggufFiles.Q4_K_M.counted, byName(name).ggufFiles.Q4_K_M.counted, 'a copy, not the catalog row itself');
  }
});

test('증거가 없거나 텐서 수가 다르면 물려받지 않는다', () => {
  const qwen06 = config('Qwen__Qwen3-0.6B');
  // 어휘를 1,000 늘린 파생(임베딩 1,024 × 1,000 × 2)
  assert.equal(parse('x/qwen3-0.6b-ext', { ...qwen06, vocab_size: qwen06.vocab_size + 1000 }, 751632384 + 2048000).ggufFiles, undefined);
  assert.equal(parseHfConfig('Qwen/Qwen3-0.6B', qwen06, 751632384 * 2).ggufFiles, undefined); // 바이트만 들어온 체크포인트
});

test('같은 목록의 파인튜닝 · 미러는 다섯 단계 모두 그 행의 파일보다 작게 세지 않는다 — config가 계산할 수 있는 값을 생략해도', () => {
  // Codex R1·R2(2026-10-23): 원본 config가 gated인 Llama 3.2의 공개 미러, head_dim을 지운 미러가 크기를 물려받지 못해 tight ↔ no가 갈렸다
  for (const [file, name] of [
    ['unsloth__Llama-3.2-1B-Instruct', 'Llama-3.2-1B-Instruct'], ['unsloth__Llama-3.2-3B-Instruct', 'Llama-3.2-3B-Instruct'],
    ['Qwen__Qwen3-0.6B', 'Qwen3-0.6B'], ['Qwen__Qwen3.6-27B', 'Qwen 3.6 27B'],
  ]) {
    const cfg = config(file);
    const inner = cfg.text_config ? 'text_config' : null;
    const strip = (keys) => {
      const copy = structuredClone(cfg);
      for (const k of keys) { delete copy[k]; if (inner) delete copy[inner][k]; }
      return copy;
    };
    const body = inner ? cfg[inner] : cfg;
    const variants = [cfg, strip(['tie_word_embeddings'])];
    if (body.head_dim === body.hidden_size / body.num_attention_heads) variants.push(strip(['head_dim']));
    const rows = LOCAL_MODELS.filter((x) => JSON.stringify(x.ggufFileSource) === JSON.stringify(byName(name).ggufFileSource));
    for (const v of variants) {
      const m = parse('someone/fine-tune', v, params(name));
      for (const { tier: t, bpw } of GPU_QUANTS) {
        for (const row of rows) {
          assert.ok(weightBytes(m, bpw, SPARK) * 1.01 >= row.ggufFiles[t].counted[1], `${name} ${t}`);
          const [, biggest] = row.ggufFiles[t].largest ?? row.ggufFiles[t].counted;
          assert.ok(Math.max(m.ggufFiles[t].counted[1], m.ggufFiles[t].largest?.[1] ?? 0) >= biggest, `${name} ${t} largest`);
        }
        assert.equal(m.ggufFiles[t].counted[0], null);
      }
    }
  }
});

test('출시 4비트 행은 키 하나라도 빠지면 물려받지 않는다', () => {
  // 물려받은 GGUF 크기가 출시본 하한을 대신하므로 엄격하게 대조한다(Codex R2)
  const gptOss120b = {
    architectures: ['GptOssForCausalLM'], experts_per_token: 4, head_dim: 64, hidden_size: 2880, intermediate_size: 2880,
    layer_types: Array.from({ length: 36 }, (_, i) => (i % 2 === 0 ? 'sliding_attention' : 'full_attention')),
    max_position_embeddings: 131072, model_type: 'gpt_oss', num_attention_heads: 64, num_experts_per_tok: 4, num_hidden_layers: 36,
    num_key_value_heads: 8, num_local_experts: 128, quantization_config: { quant_method: 'mxfp4' },
    sliding_window: 128, tie_word_embeddings: false, vocab_size: 201088,
  };
  const ev = { revision: 'b'.repeat(40), safetensorsParameters: { BF16: 2167371072, U8: 114661785600 }, safetensorsTotal: 116829156672 };
  assert.deepEqual(parseHfConfig('openai/gpt-oss-120b', gptOss120b, 65248893184, ev).ggufFiles, byName('gpt-oss-120b').ggufFiles);
  const { tie_word_embeddings: _omit, ...noTie } = gptOss120b;
  const strict = parseHfConfig('x/gpt-oss-120b', noTie, 65248893184, ev);
  assert.equal(strict.ggufFiles, undefined);
  assert.equal(strict.totalParams, 116.8); // FP4 쌍은 종래 0.1B 반올림 그대로
});

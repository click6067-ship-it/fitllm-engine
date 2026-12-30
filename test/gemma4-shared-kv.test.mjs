// Gemma 4 E2B·E4B — 뒤쪽 num_kv_shared_layers개 층은 자기 캐시가 없다(앞쪽 같은 종류 층의 K·V를 다시 읽는다). 2.25.0에서 고친 구조 오류다.
// 2.24.0까지는 전 층이 캐시를 갖고 전역 층의 헤드 폭도 256이라고 세서, 긴 문맥에서 E4B를 12% 적게, E2B를 18% 많게 셌다(128K · 16비트).
// 출처: 공식 config(test/fixtures) + 서로 다른 구현 셋 —
//   llama.cpp gemma4.cpp n_layer_kv_from_start = 전체 층 − num_kv_shared_layers
//     https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/src/models/gemma4.cpp
//   mlx-lm gemma4_text make_cache: "A cache for each layer before the KV-shared ones"
//     https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/gemma4_text/model.py
//   transformers modeling_gemma4.py first_kv_shared_layer_idx
//     https://github.com/huggingface/transformers/blob/ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6/src/transformers/models/gemma4/modeling_gemma4.py
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { GPUS, LOCAL_MODELS, appleDevice, calcKVCache, calcRuntimeOverhead, combineGpus, gpuDevice, simulate, slidingSplit } from '../engine.js';

const MiB = 1024 ** 2;
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const config = (n) => JSON.parse(readFileSync(new URL(`./fixtures/google__gemma-4-${n}-it.config.json`, import.meta.url), 'utf8')).text_config;
const headless = (name) => gpuDevice(GPUS.find((g) => g.name === name), 'linux-headless');

test('캐시를 갖는 층 = 공식 config의 앞쪽 (층 수 − num_kv_shared_layers)개, 전역 층의 헤드 폭 = global_head_dim', () => {
  for (const [n, name, sliding, full] of [['E2B', 'Gemma 4 e2b', 12, 3], ['E4B', 'Gemma 4 e4b', 20, 4]]) {
    const c = config(n);
    const owners = c.layer_types.slice(0, c.num_hidden_layers - c.num_kv_shared_layers);
    assert.equal(owners.filter((t) => t === 'sliding_attention').length, sliding, n);
    assert.equal(owners.filter((t) => t === 'full_attention').length, full, n);
    assert.deepEqual(slidingSplit(row(name)), { globalLayers: full, localLayers: sliding }, n);
    assert.equal(row(name).globalHeadDim, c.global_head_dim, n);
    assert.equal(row(name).layerCount, c.num_hidden_layers, `${n}: 층 수 자체는 그대로다`);
    // 토큰당 = 전역 층 × 2(K·V) × KV 헤드 × 전역 폭 × 2 B, 창 안에서는 지역 층이 더해진다
    const perToken = full * 2 * c.num_key_value_heads * c.global_head_dim * 2;
    const window = sliding * 2 * c.num_key_value_heads * c.head_dim * 2 * c.sliding_window;
    assert.equal(calcKVCache(row(name), 131072, 16).totalBytes, perToken * 131072 + window, n);
  }
});

test('공개 로그와 같은 크기: E4B 131,072칸 — 16비트 전역 2,048 MiB(#21325), 8비트 전역 1,088 + 슬라이딩 21.25 MiB(#22786)', () => {
  const m = row('Gemma 4 e4b');
  // https://github.com/ggml-org/llama.cpp/issues/21325 "size = 2048.00 MiB (131072 cells, 4 layers, 1/1 seqs)"
  const perToken = calcKVCache(m, 131072, 16).kvPerToken;
  assert.equal((perToken * 131072) / MiB, 2048);
  // https://github.com/ggml-org/llama.cpp/issues/22786 "1088.00 MiB (131072 cells, 4 layers)" + "21.25 MiB (1024 cells, 20 layers)"
  const q = { weightBpw: 16, kvBits: 8 };
  const card = headless('RTX 4070');
  const allocated = simulate(m, card, 131072, q).kv + calcRuntimeOverhead(m, 131072, q, card).kvOverheadGB;
  assert.equal(allocated * 1024, 1088 + 21.25);
});

test('판정: E4B FP16 · 128K · 8비트 캐시는 RTX 4070 12GB에 들어가지 않는다', () => {
  // 가중치 9.65 + 캐시 1.083 + 버퍼 0.57 + 마스크 0.125 + 0.6 = 12.03 — 캐시를 적게 세면 11.91로 "빠듯"이 된다
  const s = simulate(row('Gemma 4 e4b'), headless('RTX 4070'), 131072, { weightBpw: 16, kvBits: 8 });
  assert.equal(s.verdict, 'no', s.used.toFixed(3));
});

test('구조 값이라 모든 장비에 같다 — 맥·여러 장·GB10', () => {
  const r3090 = GPUS.find((g) => g.name === 'RTX 3090');
  for (const d of [appleDevice(32), combineGpus([r3090, r3090]), gpuDevice(GPUS.find((g) => g.name === 'DGX Spark 128GB'))]) {
    assert.equal(simulate(row('Gemma 4 e4b'), d, 131072, { weightBpw: 4, kvBits: 16 }).kv * 1024, 2048 + 20);
  }
});

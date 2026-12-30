// Regression: exact layer_types counts for sliding configs. An all-sliding config
// (full = 0) used to fall through to the 5:1 ratio fallback, inventing global layers
// whose KV grows with the full context; sliding+linear stacks likewise counted the
// linear layers as sliding-local KV.
import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { parseHfConfig, calcKVCache, slidingSplit } from '../engine.js';
import { buildExplanation } from '../bin/explain.mjs';

const BASE = {
  model_type: 'llama',
  num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8,
  hidden_size: 4096, head_dim: 128, intermediate_size: 14336, vocab_size: 128256,
  max_position_embeddings: 131072, torch_dtype: 'bfloat16',
  sliding_window: 4096, use_sliding_window: true,
};
const SIZE_8B = 16e9;
const PER_LAYER_TOKEN = 2 * 8 * 128 * 2; // K+V × kvHeads × headDim × F16 bytes

test('all-sliding layer_types: no global layers, KV capped at the window', () => {
  const m = parseHfConfig('x/all-sliding', { ...BASE, layer_types: Array(32).fill('sliding_attention') }, SIZE_8B);
  assert.equal(m.globalAttnLayers, 0);
  assert.equal(m.slidingAttnLayers, 32);
  assert.equal(m.slidingPattern, '1:0');
  assert.deepEqual(slidingSplit(m), { globalLayers: 0, localLayers: 32 });
  const capped = PER_LAYER_TOKEN * 32 * 4096;
  assert.equal(calcKVCache(m, 4096, 16).totalBytes, capped);
  assert.equal(calcKVCache(m, 131072, 16).totalBytes, capped);
  assert.equal(calcKVCache(m, 131072, 16).kvPerToken, 0);
});

test('sliding + linear + full: linear layers hold no KV', () => {
  const m = parseHfConfig('x/mixed', {
    ...BASE, model_type: 'qwen3_5', num_hidden_layers: 40,
    layer_types: [
      ...Array(10).fill('full_attention'),
      ...Array(20).fill('sliding_attention'),
      ...Array(10).fill('linear_attention'),
    ],
    linear_num_key_heads: 16, linear_num_value_heads: 32,
    linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4,
  }, SIZE_8B);
  assert.equal(m.globalAttnLayers, 10);
  assert.equal(m.slidingAttnLayers, 20);
  assert.equal(m.linearAttn.layers, 10);
  assert.deepEqual(slidingSplit(m), { globalLayers: 10, localLayers: 20 });
  assert.equal(
    calcKVCache(m, 131072, 16).totalBytes,
    PER_LAYER_TOKEN * (10 * 131072 + 20 * 4096),
  );

  const basis = buildExplanation({
    model: m,
    device: { type: 'apple', memoryGB: 64, env: 'apple-unified' },
    simulation: { verdict: 'yes', param: 1, kv: 1, linearState: 0, rtDyn: 0, reserve: 0, used: 2, free: 62, weightBpw: 8, kvBits: 16 },
    quantLabel: '8-bit', kvBits: 16, ctx: 131072,
  });
  assert.equal(basis.attention.kvLayers, 30);
  assert.equal(basis.attention.slidingLayers, 20);
  assert.equal(basis.attention.globalLayers, 10);
});

test('sliding + linear with no full layers: KV still capped', () => {
  const m = parseHfConfig('x/sliding-linear', {
    ...BASE, model_type: 'qwen3_5',
    layer_types: [...Array(16).fill('sliding_attention'), ...Array(16).fill('linear_attention')],
    linear_num_key_heads: 16, linear_num_value_heads: 32,
    linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4,
  }, SIZE_8B);
  assert.equal(m.globalAttnLayers, 0);
  assert.equal(m.slidingAttnLayers, 16);
  assert.equal(calcKVCache(m, 131072, 16).totalBytes, PER_LAYER_TOKEN * 16 * 4096);
});

test('catalog-style models keep their split (explicit global, ratio fallback)', () => {
  assert.deepEqual(slidingSplit({ layerCount: 42, globalAttnLayers: 7 }), { globalLayers: 7, localLayers: 35 });
  assert.deepEqual(slidingSplit({ layerCount: 36, slidingPattern: '5:1' }), { globalLayers: 6, localLayers: 30 });
});

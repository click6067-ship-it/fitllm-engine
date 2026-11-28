import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { calcKVCache, LOCAL_MODELS } from '../engine.js';

const snapshots = JSON.parse(readFileSync(new URL('./fixtures/november-2026-model-configs.json', import.meta.url)));
const refs = JSON.parse(readFileSync(new URL('./fixtures/gguf-file-sizes-2026-10-23.json', import.meta.url))).largestReferenceFile;

for (const [name, { id, revision, parameters, config: c, index }] of Object.entries(snapshots)) {
  test(`${name}: pinned geometry, stored parameters and KV below/above the window`, () => {
    const model = LOCAL_MODELS.find((m) => m.name === name);
    assert.ok(model?.aliases.includes(id));
    assert.match(revision, /^[0-9a-f]{40}$/);
    const count = Object.values(parameters).reduce((sum, n) => sum + n, 0);
    assert.equal(model.totalParams, count / 1e9);
    if (index) assert.equal(index.total_size, (parameters.BF16 || 0) * 2 + (parameters.F32 || 0) * 4);
    assert.equal(model.layerCount, c.num_hidden_layers);
    assert.equal(model.attnHeads, c.num_attention_heads);
    assert.equal(model.hiddenSize, c.hidden_size);
    assert.equal(model.maxContext, c.max_position_embeddings);
    if (c.num_experts) {
      assert.equal(model.numExperts, c.num_experts);
      assert.equal(model.expertsPerToken, c.num_experts_per_tok);
    }
    for (const ctx of [512, 8192, model.maxContext]) {
      let expected;
      if (c.kv_lora_rank) {
        expected = 2 * ctx * (c.kv_lora_rank + c.qk_rope_head_dim) * c.num_hidden_layers;
      } else {
        assert.equal(c.layer_types.length, c.num_hidden_layers);
        assert.ok(c.layer_types.every((t) => ['full_attention', 'sliding_attention'].includes(t)));
        const tokens = c.layer_types.reduce((sum, t) => sum + (t === 'full_attention' ? ctx : Math.min(ctx, c.sliding_window)), 0);
        expected = 2 * 2 * c.num_key_value_heads * c.head_dim * tokens;
      }
      assert.equal(calcKVCache(model, ctx, 16).totalBytes, expected);
    }
    assert.ok(refs[name].Q4_K_M);
    for (const { source, file } of Object.values(refs[name])) {
      assert.match(source, /@[0-9a-f]{40}$/);
      assert.doesNotMatch(file, /dspark|mtp|mmproj|projector/i);
    }
  });
}

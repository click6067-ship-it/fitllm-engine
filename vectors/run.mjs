#!/usr/bin/env node
// Conformance runner — an implementation conforms if every vector passes.
import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { LOCAL_MODELS, GPUS, appleDevice, gpuDevice, simulate, simulateOffload, calcKVCache, calcLinearState, calcRuntimeOverhead } from '../engine.js';

const { vectors, version } = JSON.parse(readFileSync(new URL('./fit-vectors-v1.json', import.meta.url), 'utf8'));
const byModel = (n) => LOCAL_MODELS.find((m) => m.name === n);
const toDevice = (d) => (d.type === 'mac' ? appleDevice(d.ram, { chip: d.chip, prefillStep: d.prefillStep }) : gpuDevice(GPUS.find((g) => g.name === d.gpu), d.env));
let pass = 0, fail = 0;
for (const v of vectors) {
  try {
    const model = byModel(v.model);
    assert.ok(model, `unknown model ${v.model}`);
    if (v.kind === 'kv_total_bytes') assert.equal(calcKVCache(model, v.ctx, v.kvBits).totalBytes, v.expect);
    else if (v.kind === 'kv_per_token_bytes') assert.equal(calcKVCache(model, v.ctx ?? 1, v.kvBits).kvPerToken, v.expect);
    else if (v.kind === 'linear_state_bytes') assert.equal(calcLinearState(model).totalBytes, v.expect);
    else if (v.kind === 'verdict') assert.equal(simulate(model, toDevice(v.device), v.ctx, { weightBpw: v.weightBpw, kvBits: v.kvBits }).verdict, v.expect);
    else if (v.kind === 'one_card_bytes') { // what llama.cpp allocates next to the weights on one graphics card, term by term
      const quant = { weightBpw: v.weightBpw, kvBits: v.kvBits };
      const s = simulate(model, toDevice(v.device), v.ctx, quant);
      const extra = calcRuntimeOverhead(model, v.ctx, quant, s.device);
      const bytes = (gib) => Math.round(gib * 1024 ** 3);
      assert.deepEqual({ kvBytes: bytes(s.kv + extra.kvOverheadGB), bufferBytes: bytes(extra.activationOverheadGB) }, v.expect);
    }
    else if (v.kind === 'mac_bytes') { // what MLX (or llama.cpp for a GGUF tier) allocates next to the weights on a Mac, term by term
      const quant = { weightBpw: v.weightBpw, kvBits: v.kvBits };
      const s = simulate(model, toDevice(v.device), v.ctx, quant);
      const extra = calcRuntimeOverhead(model, v.ctx, quant, s.device);
      const bytes = (gib) => Math.round(gib * 1024 ** 3);
      assert.deepEqual({
        scaleBytes: bytes(extra.paramOverheadGB), kvBytes: bytes(s.kv + extra.kvOverheadGB),
        tableBytes: bytes(extra.promptTableGB), workBytes: bytes(extra.activationOverheadGB - extra.promptTableGB),
      }, v.expect);
    }
    else if (v.kind === 'card_and_ram') { // one graphics card with part of the expert layers in system RAM
      const o = simulateOffload(model, toDevice(v.device), v.ctx, { weightBpw: v.weightBpw, kvBits: v.kvBits }, { systemRamGB: v.systemRamGB });
      const bytes = (gib) => Math.round(gib * 1024 ** 3);
      assert.deepEqual({
        verdict: o.verdict, layersInRam: o.layers, cpuMoe: o.cpuMoe,
        cardWeightsBytes: bytes(o.cardWeightsGB), cardUsedBytes: bytes(o.cardUsedGB), ramWeightsBytes: bytes(o.ramWeightsGB),
      }, v.expect);
    }
    else throw new Error(`unknown kind ${v.kind}`);
    pass++; console.log(`PASS ${v.id}`);
  } catch (e) { fail++; console.error(`FAIL ${v.id}: ${e.message}`); }
}
console.log(`\nfit-vectors v${version}: ${pass}/${pass + fail} pass`);
process.exit(fail ? 1 : 0);

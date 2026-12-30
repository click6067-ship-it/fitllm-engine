// 설치 검사(.github/workflows/verify-install-paths.yml)는 배포된 바이너리가 정해진 판정을 내는지 본다. 엔진이 그 판정을 바꾸면 같은 PR에서
// 여기서 걸려야 한다 — 2.25.0은 Granite 4.2 30B · RTX 4090 · 8K를 빠듯에서 들어감으로 바꾸면서 워크플로를 빠뜨렸다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const BIN = new URL('../bin/fitllm.mjs', import.meta.url).pathname;
const lines = readFileSync(new URL('../.github/workflows/verify-install-paths.yml', import.meta.url), 'utf8')
  .split('\n').filter((line) => !line.trim().startsWith('#'));

test('the install check expects the verdicts this engine gives', () => {
  const seen = { captured: 0, 'exit 0': 0, 'exit 1': 0 };
  for (const [i, line] of lines.entries()) {
    const call = line.match(/fitllm"? '([^']+)' --gpu '([^']+)'(?: --ctx (\d+))?/);
    if (!call) continue;
    const [, model, gpu, ctx] = call;
    const run = spawnSync(process.execPath, [BIN, model, '--gpu', gpu, ...(ctx ? ['--ctx', ctx] : [])], { encoding: 'utf8' });
    const label = `line "${line.trim()}" → ${run.stdout.split('\n')[0]}`;
    if (/\/dev\/null/.test(line)) { // 종료 코드만 본다: `if fitllm …; then`은 안 들어가는 모델이다
      const want = /^\s*if /.test(line) ? 1 : 0;
      assert.equal(run.status, want, label);
      seen[`exit ${want}`]++;
      continue;
    }
    // 출력을 담는 호출: 같은 단계의 grep·-notmatch가 찾는 판정이 실제로 나와야 한다
    const end = lines.findIndex((l, k) => k > i && /^\s*- name:/.test(l));
    const words = lines.slice(i + 1, end).join('\n').match(/'(FITS|TIGHT|WON'T FIT)'/g)?.map((w) => w.slice(1, -1)) || [];
    assert.ok(words.length, `${label}: no expected verdict found`);
    for (const word of words) assert.ok(run.stdout.includes(` ${word} — ${model}`), `expects ${word}: ${label}`);
    seen.captured++;
  }
  // 워크플로 모양이 바뀌어 아무것도 확인하지 않는 일을 막는다
  assert.ok(seen.captured >= 3 && seen['exit 0'] >= 1 && seen['exit 1'] >= 1, JSON.stringify(seen));
});

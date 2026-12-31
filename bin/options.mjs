// 명령줄을 읽는다. 알아듣지 못한 낱말을 말없이 버리면 다른 질문의 답에 종료 코드 0을 주게 된다 — 모르는 것 · 값이 빠진 것 · 겹친 것은 모두 오류(2)다.
const WITH_VALUE = { // 이름: 보기
  '--gpu': '"RTX 4090"', '--mac': '64', '--env': 'linux-headless', '--system-ram': '32', '--quant': 'Q4_K_M', '--ctx': '32768', '--kv': '8', '--count': '2',
  '--measured': '15.3', '--kind': 'system_total_peak', '--unit': 'GiB', '--runtime': '"llama.cpp b6400"',
};
const SWITCHES = ['--detect', '--json', '--why', '--list', '--from-ollama', '--help', '--version'];
const ALL = [...Object.keys(WITH_VALUE), '--top', ...SWITCHES];

// → { flag(이름) 값, has(이름), words 옵션이 아닌 낱말, literal '--' 뒤에 적힌 모델 이름인가(그때는 명령 이름으로도 옵션으로도 읽지 않는다) }
export function readOptions(args) {
  const given = new Map();
  const words = [];
  const end = args.indexOf('--');
  const own = end < 0 ? args : args.slice(0, end);
  for (let i = 0; i < own.length; i++) {
    if (!/^-./.test(own[i])) { words.push(own[i]); continue; }
    const [, name, inline] = /^([^=]*)(?:=(.*))?$/s.exec(own[i] === '-h' ? '--help' : own[i]); // --ctx=32768은 --ctx 32768과 같다
    if (!ALL.includes(name)) throw new Error(`unknown option ${name} — the options are ${ALL.join(' ')} (put a run command you paste in quotes)`);
    if (given.has(name)) throw new Error(`${name} is given twice — keep one of them`);
    let value = inline;
    const next = own[i + 1] ?? '';
    if (name in WITH_VALUE) {
      if (value === undefined && !/^-(?!\d)/.test(next)) { value = next; i++; }
      if (!value) throw new Error(`${name} needs a value, e.g. ${name} ${WITH_VALUE[name]}`);
    } else if (name === '--top') {
      if (value === undefined && /^\d+$/.test(next)) { value = next; i++; }
      if (value !== undefined && !/^[1-9]\d*$/.test(value)) throw new Error(`--top takes a number, e.g. --top 5 (got "${value}")`);
    } else if (value !== undefined) throw new Error(`${name} takes no value`);
    given.set(name, value);
  }
  const others = given.size > 1 || end >= 0 || words.length > (given.has('--help') && /^(?:scan|measure)$/.test(words[0]) ? 1 : 0); // scan --help는 도움말이다
  const alone = ['--help', '--version', '--list'].find((name) => given.has(name) && others);
  if (alone) throw new Error(`${alone} stands alone, so nothing was calculated`);
  const devices = ['--gpu', '--mac', '--detect'].filter((name) => given.has(name));
  if (devices.length > 1) throw new Error(`${devices.join(' and ')} name different hardware — keep one of them`);
  if (given.has('--count') && !given.has('--gpu')) throw new Error('--count is the number of --gpu cards');
  return { flag: (name) => given.get(name), has: (name) => given.has(name), words: end < 0 ? words : [...words, ...args.slice(end + 1)], literal: end >= 0 && words.length === 0 };
}

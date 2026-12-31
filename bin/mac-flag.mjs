// --mac 값 → 맥 한 대. '64' · '64GB' · 'M5 Pro 48' — 칩을 주면 긴 프롬프트에 드는 메모리를 그 칩으로 센다. 읽지 못하면 던진다.
import { MACBOOK_RAM_GROUPS, appleChipName, appleDevice } from '../engine.js';

export function readMacFlag(value) {
  const [, chipText, ramText] = /^\s*(?:(?:apple\s+)?(m\d+(?:\s+[a-z]+)?)\s+)?(\d+)\s*(?:gb)?\s*$/i.exec(value) || [];
  const ram = Number(ramText);
  if (!(ram >= 8)) throw new Error(`--mac needs RAM in GB, with or without the chip (e.g. --mac 64 or --mac "M5 Pro 48")${ramText ? '' : ` (got "${value}")`}`);
  const chip = chipText ? appleChipName(chipText) : null;
  if (chipText && chip?.toLowerCase() !== chipText.toLowerCase().replace(/\s+/g, ' ')) {
    throw new Error(`unknown Apple chip: "${chipText}" — one of: ${Object.keys(MACBOOK_RAM_GROUPS).join(', ')}`);
  }
  return appleDevice(ram, { chip });
}

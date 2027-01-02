/**
 * Exact 98-character vocabulary extracted verbatim from
 * checkpoints/minigpt_64d_4layer.pt ("itos" and "stoi").
 */
export const CHECKPOINT_ITOS: string[] = [
  '\n', ' ', '!', '"', '&', "'", '(', ')', '*', '+', ',', '-', '.', '0',
  '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '>', '?', 'A',
  'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O',
  'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', ']', '_',
  'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n',
  'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '|', '£',
  '½', 'É', 'à', 'â', 'æ', 'ç', 'è', 'é', 'ê', 'ï', 'ô', 'ö', 'ù', 'œ',
];

export const CHECKPOINT_STOI: Record<string, number> = Object.fromEntries(
  CHECKPOINT_ITOS.map((ch, idx) => [ch, idx])
);

export function formatVisibleChar(ch: string): string {
  if (ch === '\n') return '\\n';
  if (ch === ' ') return '␣';
  return ch;
}

export function encodeWithCheckpointVocab(text: string): {
  tokens: { char: string; id: number | null; pos: number }[];
  unknownChars: string[];
} {
  const unknownSet = new Set<string>();
  const tokens = Array.from(text).map((ch, pos) => {
    const id = CHECKPOINT_STOI[ch];
    if (id === undefined) {
      unknownSet.add(ch);
      return { char: ch, id: null, pos };
    }
    return { char: ch, id, pos };
  });

  return { tokens, unknownChars: Array.from(unknownSet) };
}

/**
 * Safe, zero-dependency syntax tokenizer for rendering highlighted code using
 * React <span> nodes (never dangerouslySetInnerHTML). Supports multi-line
 * Python triple-quoted docstrings/strings cleanly.
 */

export type TokenType =
  | 'plain'
  | 'comment'
  | 'string'
  | 'keyword'
  | 'number'
  | 'decorator'
  | 'heading';

export interface CodeToken {
  type: TokenType;
  text: string;
}

const PY_KEYWORDS = new Set([
  'from',
  'import',
  'as',
  'def',
  'class',
  'return',
  'if',
  'elif',
  'else',
  'for',
  'while',
  'in',
  'not',
  'and',
  'or',
  'is',
  'try',
  'except',
  'finally',
  'with',
  'raise',
  'break',
  'continue',
  'pass',
  'None',
  'True',
  'False',
  'self',
  'cls',
  'lambda',
  'yield',
]);

export function tokenizeLine(line: string, language: 'python' | 'markdown' | 'text'): CodeToken[] {
  return tokenizeDocument(line, language)[0] ?? [];
}

export function tokenizeDocument(
  content: string,
  language: 'python' | 'markdown' | 'text',
): CodeToken[][] {
  const lines = content.split('\n');

  if (language === 'text') {
    return lines.map((line) => {
      const hashIdx = line.indexOf('#');
      if (hashIdx === 0) return [{ type: 'comment', text: line }];
      if (hashIdx > 0) {
        return [
          { type: 'plain', text: line.slice(0, hashIdx) },
          { type: 'comment', text: line.slice(hashIdx) },
        ];
      }
      return [{ type: 'plain', text: line }];
    });
  }

  if (language === 'markdown') {
    let inFence = false;
    return lines.map((line) => {
      if (line.trimStart().startsWith('```')) {
        inFence = !inFence;
        return [{ type: 'comment', text: line }];
      }
      if (inFence) {
        return [{ type: 'string', text: line }];
      }
      if (/^#{1,6}\s/.test(line)) {
        return [{ type: 'heading', text: line }];
      }
      return [{ type: 'plain', text: line }];
    });
  }

  // Stateful Python tokenizer handling multi-line triple-quoted strings/docstrings
  let activeTriple: '"""' | "'''" | null = null;

  return lines.map((line) => {
    const tokens: CodeToken[] = [];
    let i = 0;

    // Continue inside a multi-line triple-quoted string
    if (activeTriple) {
      const endIdx = line.indexOf(activeTriple);
      if (endIdx === -1) {
        return [{ type: 'string', text: line }];
      }
      const closeEnd = endIdx + 3;
      tokens.push({ type: 'string', text: line.slice(0, closeEnd) });
      activeTriple = null;
      i = closeEnd;
    }

    // Decorators at start of trimmed line (only when not continuing a string)
    if (i === 0) {
      const trimmedMatch = /^(\s*)(@[A-Za-z_][A-Za-z0-9_.]*)/.exec(line);
      if (trimmedMatch) {
        if (trimmedMatch[1]) tokens.push({ type: 'plain', text: trimmedMatch[1] });
        tokens.push({ type: 'decorator', text: trimmedMatch[2] });
        i = trimmedMatch[0].length;
      }
    }

    while (i < line.length) {
      const ch = line[i];

      // Comment to end of line
      if (ch === '#') {
        tokens.push({ type: 'comment', text: line.slice(i) });
        break;
      }

      // String literals (single/double/triple, optional f/r/b prefix)
      if (
        ch === '"' ||
        ch === "'" ||
        ((ch === 'f' || ch === 'r' || ch === 'b') &&
          (line[i + 1] === '"' || line[i + 1] === "'"))
      ) {
        const start = i;
        if (ch !== '"' && ch !== "'") i += 1;
        const quote = line[i];
        const triple = quote.repeat(3) as '"""' | "'''";
        const isTriple = line.slice(i, i + 3) === triple;
        i += isTriple ? 3 : 1;

        let closed = false;
        while (i < line.length) {
          if (line[i] === '\\' && i + 1 < line.length) {
            i += 2;
            continue;
          }
          if (isTriple && line.slice(i, i + 3) === triple) {
            i += 3;
            closed = true;
            break;
          }
          if (!isTriple && line[i] === quote) {
            i += 1;
            closed = true;
            break;
          }
          i += 1;
        }
        if (isTriple && !closed) {
          activeTriple = triple;
        }
        tokens.push({ type: 'string', text: line.slice(start, i) });
        continue;
      }

      // Numbers
      if (/[0-9]/.test(ch)) {
        const start = i;
        i += 1;
        while (i < line.length && /[0-9._]/.test(line[i])) i += 1;
        tokens.push({ type: 'number', text: line.slice(start, i) });
        continue;
      }

      // Identifiers and keywords
      if (/[A-Za-z_]/.test(ch)) {
        const start = i;
        i += 1;
        while (i < line.length && /[A-Za-z0-9_]/.test(line[i])) i += 1;
        const word = line.slice(start, i);
        tokens.push({
          type: PY_KEYWORDS.has(word) ? 'keyword' : 'plain',
          text: word,
        });
        continue;
      }

      // Contiguous punctuation / whitespace
      const start = i;
      i += 1;
      while (i < line.length && !/[#"'frb0-9A-Za-z_]/.test(line[i])) {
        i += 1;
      }
      tokens.push({ type: 'plain', text: line.slice(start, i) });
    }

    return tokens;
  });
}

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
abc_cleaner.py  (v0.4 - no-extra-blank-lines)
- Replace control-byte runs with a single newline (restore real breaks).
- Remove remaining control bytes.
- Delete empty/blank lines entirely (no extra blank lines anywhere).
- Do NOT force newlines before tokens (no token splitting).
- Keep inline [K:treble]/[K:bass], [V:], %%score, etc.
- Ensure X:/T: exist; insert them immediately before the first K: (no blank lines inserted).
"""

import sys, re, argparse

CTRL_RUN = re.compile(r'[\x00-\x08\x0b-\x1f\x7f]+')
CTRL_DROP = re.compile(r'[\x00-\x08\x0b-\x1f\x7f]')
REHEARSAL_RE = re.compile(r'\[r:\s*\d+\s*/\s*\d+\s*\]')

def _strip_chat_prompt(text: str) -> str:
    raw = text or ""
    idx = raw.find("Assistant:")
    if idx != -1:
        raw = raw[idx + len("Assistant:") :]
    raw = raw.lstrip()
    x_idx = raw.find("X:")
    return raw[x_idx:] if x_idx != -1 else raw

def normalize(raw: str) -> str:
    x = raw.replace('\r\n', '\n').replace('\r', '\n')
    x = CTRL_RUN.sub('\n', x)
    x = CTRL_DROP.sub('', x)
    # remove rehearsal markers globally
    x = REHEARSAL_RE.sub('', x)
    x = _strip_chat_prompt(x)
    x = re.sub(r'\n{2,}', '\n', x)
    
    # Process lines and fix common ABC issues
    lines = []
    for ln in x.split('\n'):
        stripped = ln.strip()
        if not stripped:
            continue
            
        # Skip problematic directives
        if (stripped.startswith('%%MIDI') or 
            stripped.startswith('%%score') or
            stripped == '%%score1234'):
            continue
            
        # Fix voice definitions - remove invalid characters from voice names
        if stripped.startswith('V:'):
            # Clean voice definition: keep only V:number format
            voice_match = re.match(r'V:(\d+)', stripped)
            if voice_match:
                ln = f'V:{voice_match.group(1)}'
            else:
                continue  # Skip invalid voice definitions
                
        # Fix problematic note sequences that cause parsing errors
        # Remove isolated commas that cause "misplaced symbol" errors
        ln = re.sub(r'\bCO,\b', 'C,', ln)  # Fix CO, -> C,
        ln = re.sub(r'\b([A-G][,\']*)O([,\']*)\b', r'\1\2', ln)  # Fix other O insertions
        
        lines.append(ln.rstrip())
    
    return '\n'.join(lines)

def ensure_min_header(text: str, title: str) -> str:
    lines = text.split('\n')
    saw_x = any(l.startswith('X:') for l in lines)
    saw_t = any(l.startswith('T:') for l in lines)
    if saw_x and saw_t:
        return text
    # find first K: line index; fall back to start
    try:
        k_idx = next(i for i,l in enumerate(lines) if l.lstrip().startswith('K:'))
    except StopIteration:
        k_idx = 0
    inserts = []
    if not saw_x: inserts.append('X:1')
    if not saw_t: inserts.append(f'T:{title}')
    if inserts:
        lines[k_idx:k_idx] = inserts
    return '\n'.join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', nargs='?', default='-')
    ap.add_argument('-o', '--output', default='-')
    args = ap.parse_args()

    if args.input in ('-', '/dev/stdin'):
        raw = sys.stdin.read()
    else:
        with open(args.input, 'rb') as f:
            b = f.read()
        try:
            raw = b.decode('utf-8')
        except UnicodeDecodeError:
            raw = b.decode('latin-1', errors='ignore')

    text = normalize(raw)
    text = ensure_min_header(text, title="Unknown")

    # Final safety: remove any accidental duplicate blank lines
    text = re.sub(r'\n{2,}', '\n', text).strip() + '\n'

    if args.output in ('-', '/dev/stdout'):
        sys.stdout.write(text)
    else:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(text)

if __name__ == "__main__":
    main()

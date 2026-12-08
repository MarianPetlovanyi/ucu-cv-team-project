#!/usr/bin/env python3
"""Convert the report's markdown appendices (journal.md, llm_log.md) to LaTeX.

Usage (from report/):
    python3 md2tex.py journal.md journal.tex
    python3 md2tex.py llm_log.md llm_log.tex

The first line of the markdown (its own title) is skipped, as in the Typst
version; change it with --skip N. Headings: '#' -> \\section, '##' ->
\\subsection, '###' -> \\subsubsection. The output is \\input by report.tex,
which must load booktabs, tabularx, array and enumitem, and map the Unicode
symbols (newunicodechar).

Supported markdown (what the two files use): ATX headings, paragraphs,
'---' rules, bullet lists (*, -, +) and numbered lists with indented or lazy
continuation lines, pipe tables (-> booktabs tabular, or tabularx with one
wrapping column when the table is too wide), **bold**, *italic* / _italic_,
`inline code`, [links](url) (-> link text) and <autolinks> (-> plain text).
LaTeX special characters are escaped; straight double quotes become ``...''.
"""
import argparse
import re
import sys

# ---------------------------------------------------------------- inline

_SPECIAL = {
    '\\': r'\textbackslash{}', '{': r'\{', '}': r'\}', '$': r'\$', '&': r'\&',
    '%': r'\%', '#': r'\#', '_': r'\_', '~': r'\textasciitilde{}',
    '^': r'\textasciicircum{}', '<': r'\textless{}', '>': r'\textgreater{}',
    '|': r'\textbar{}',
}

# control characters used as markers while the text is being escaped
B_OPEN, I_OPEN, CLOSE, CODE = '\x01', '\x02', '\x03', '\x04'


def escape(text):
    return ''.join(_SPECIAL.get(ch, ch) for ch in text)


def escape_code(text):
    out = escape(text)
    out = out.replace('--', '-{}-')          # no en-dash ligature in code
    out = out.replace('/', r'/\allowbreak{}')  # long paths may break after '/'
    out = out.replace("'", r'\textquotesingle{}')
    out = out.replace('`', r'\textasciigrave{}')
    return r'\texttt{' + out + '}'


def smart_quotes(text):
    # opening quote after start, whitespace or an opening bracket/dash/slash
    text = re.sub(r'(^|(?<=[\s(\[{/\-' + B_OPEN + I_OPEN + r']))"', r'\1``', text)
    return text.replace('"', "''")


def inline(text):
    codes = []

    def keep_code(m):
        codes.append(m.group(2).strip() if m.group(2).strip() else m.group(2))
        return f'{CODE}{len(codes) - 1}{CODE}'

    text = re.sub(r'(`+)(.+?)\1', keep_code, text, flags=re.S)
    # links -> their text; autolinks -> the address as code-like plain text
    text = re.sub(r'\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)', r'\1', text)
    text = re.sub(r'<((?:https?|mailto):[^>\s]+)>', r'\1', text)
    # emphasis: bold first, then italic (CommonMark-like flanking rules)
    text = re.sub(r'(?<![\\*])\*\*(?=[^\s*])(.+?)(?<=[^\s*])\*\*(?!\*)',
                  B_OPEN + r'\1' + CLOSE, text, flags=re.S)
    text = re.sub(r'(?<![\w_])__(?=\S)(.+?)(?<=\S)__(?![\w_])',
                  B_OPEN + r'\1' + CLOSE, text, flags=re.S)
    text = re.sub(r'(?<![\w*\\])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])',
                  I_OPEN + r'\1' + CLOSE, text, flags=re.S)
    text = re.sub(r'(?<![\w_\\])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_])',
                  I_OPEN + r'\1' + CLOSE, text, flags=re.S)
    text = escape(text)
    text = smart_quotes(text)
    text = re.sub(r'(\d) \\%', r'\1~\\%', text)  # keep "35 %" together
    text = (text.replace(B_OPEN, r'\textbf{').replace(I_OPEN, r'\emph{')
            .replace(CLOSE, '}'))
    text = re.sub(CODE + r'(\d+)' + CODE, lambda m: escape_code(codes[int(m.group(1))]), text)
    return text


# ---------------------------------------------------------------- blocks

HEADING = re.compile(r'^(#{1,6})\s+(.*?)\s*#*\s*$')
RULE = re.compile(r'^ {0,3}([-*_])(\s*\1){2,}\s*$')
BULLET = re.compile(r'^( {0,3})([*+-])\s+(.*)$')
ORDERED = re.compile(r'^( {0,3})(\d{1,9})[.)]\s+(.*)$')
TABLE_ROW = re.compile(r'^\s*\|.*\|\s*$')
TABLE_SEP = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$')
SECTIONS = {1: 'section', 2: 'subsection', 3: 'subsubsection', 4: 'paragraph'}

LINE_PT = 496.0      # \linewidth of report.tex (A4, 1.75 cm margins)
COLSEP_PT = 12.0     # 2 \tabcolsep


def split_row(line):
    line = line.strip()
    if line.startswith('|'):
        line = line[1:]
    if line.endswith('|'):
        line = line[:-1]
    # split on '|' outside code spans
    cells, cur, in_code = [], '', False
    for ch in line:
        if ch == '`':
            in_code = not in_code
        if ch == '|' and not in_code:
            cells.append(cur.strip())
            cur = ''
        else:
            cur += ch
    cells.append(cur.strip())
    return cells


def natural_width(cell):
    """Rough width in pt of a cell set in Latin Modern at \\footnotesize."""
    w = 0.0
    for ch in re.sub(r'[*`]', '', cell):
        if ch.isdigit() or ch.islower():
            w += 4.0
        elif ch.isupper():
            w += 5.6
        elif ch == ' ':
            w += 2.7
        elif ch in '.,:;()[]/|-\'':
            w += 2.6
        else:
            w += 6.0
    return w


def protect_bracket(tex):
    # a cell or item starting with '[' would be read as an optional argument
    return '{}' + tex if tex.startswith('[') else tex


def table_to_tex(lines):
    header = split_row(lines[0])
    seps = split_row(lines[1])
    rows = [split_row(l) for l in lines[2:]]
    n = len(header)
    rows = [(r + [''] * n)[:n] for r in rows]
    align = []
    for s in (seps + ['---'] * n)[:n]:
        s = s.strip()
        if s.startswith(':') and s.endswith(':'):
            align.append('c')
        elif s.endswith(':'):
            align.append('r')
        else:
            align.append('l')
    widths = [max(natural_width(r[i]) for r in [header] + rows) for i in range(n)]
    natural = sum(widths) + (n - 1) * COLSEP_PT
    if natural > LINE_PT:
        wide = widths.index(max(widths))
        spec = ''.join(r'>{\raggedright\arraybackslash}X' if i == wide else a
                       for i, a in enumerate(align))
        begin, end = r'\begin{tabularx}{\linewidth}{@{}' + spec + '@{}}', r'\end{tabularx}'
    else:
        begin, end = r'\begin{tabular}{@{}' + ''.join(align) + '@{}}', r'\end{tabular}'

    def row_tex(cells):
        return protect_bracket(' & '.join(inline(c) for c in cells)) + r' \\'

    out = [r'\begin{center}\footnotesize', begin, r'\toprule', row_tex(header), r'\midrule']
    out += [row_tex(r) for r in rows]
    out += [r'\bottomrule', end, r'\end{center}', '']
    return out


def convert(md_lines):
    out = []
    para = []
    i = 0
    n = len(md_lines)

    def flush_para():
        if para:
            out.append(inline('\n'.join(l.strip() for l in para)))
            out.append('')
            para.clear()

    while i < n:
        line = md_lines[i].rstrip('\n').rstrip()
        if not line.strip():
            flush_para()
            i += 1
            continue
        m = HEADING.match(line)
        if m:
            flush_para()
            level = len(m.group(1))
            out.append('\\' + SECTIONS.get(level, 'paragraph') + '{' + inline(m.group(2)) + '}')
            out.append('')
            i += 1
            continue
        if RULE.match(line) and not para:
            out.append(r'\par\medskip\noindent\rule{\linewidth}{0.4pt}\par')
            out.append('')
            i += 1
            continue
        if TABLE_ROW.match(line) and i + 1 < n and TABLE_SEP.match(md_lines[i + 1].rstrip()):
            flush_para()
            tbl = []
            while i < n and TABLE_ROW.match(md_lines[i].rstrip()):
                tbl.append(md_lines[i].rstrip())
                i += 1
            out.extend(table_to_tex(tbl))
            continue
        mb, mo = BULLET.match(line), ORDERED.match(line)
        # a bullet list (or a numbered one starting at 1) may interrupt a paragraph
        if mb or (mo and (not para or mo.group(2) == '1')):
            flush_para()
            i = convert_list(md_lines, i, out)
            continue
        para.append(line)
        i += 1
    flush_para()
    return out


def convert_list(md_lines, i, out):
    n = len(md_lines)
    first = md_lines[i].rstrip()
    ordered = ORDERED.match(first) is not None and BULLET.match(first) is None
    item_re = ORDERED if ordered else BULLET
    start = int(ORDERED.match(first).group(2)) if ordered else 1
    env = 'enumerate' if ordered else 'itemize'
    out.append(r'\begin{' + env + '}' + (f'[start={start}]' if ordered and start != 1 else ''))
    items = []          # list of lists of paragraphs (each a list of lines)
    while i < n:
        line = md_lines[i].rstrip()
        m = item_re.match(line)
        if m:
            items.append([[m.group(3)]])
            i += 1
            continue
        if not line.strip():
            # blank: the list goes on if the next non-blank line is an item
            # or an indented continuation (a new paragraph inside the item)
            j = i + 1
            while j < n and not md_lines[j].strip():
                j += 1
            if j < n and item_re.match(md_lines[j].rstrip()):
                i = j
                continue
            if j < n and md_lines[j].startswith('  ') and items:
                items[-1].append([])
                i = j
                continue
            i = j
            break
        if HEADING.match(line) or TABLE_ROW.match(line) or RULE.match(line) or (
                (BULLET.match(line) or ORDERED.match(line)) and not line.startswith('  ')):
            break
        items[-1][-1].append(line.strip())     # indented or lazy continuation
        i += 1
    for paras in items:
        texts = [inline('\n'.join(p)) for p in paras if p]
        out.append(r'\item ' + protect_bracket('\n\n'.join(texts)))
    out.append(r'\end{' + env + '}')
    out.append('')
    return i


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--skip', type=int, default=1, help='leading lines to skip (default 1: the md title)')
    a = ap.parse_args()
    with open(a.src, encoding='utf-8') as f:
        lines = f.read().split('\n')[a.skip:]
    body = convert(lines)
    while body and body[-1] == '':
        body.pop()
    head = [f'% Generated by md2tex.py from {a.src} (first {a.skip} line(s) skipped). Do not edit:',
            f'% re-run  python3 md2tex.py {a.src} {a.dst}  after changing the markdown.', '']
    with open(a.dst, 'w', encoding='utf-8') as f:
        f.write('\n'.join(head + body) + '\n')
    print(f'{a.src} -> {a.dst}: {len(body)} lines', file=sys.stderr)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Playbook ACE: przyrostowe (delta) zmiany zamiast przepisywania całości.

Format wpisu w agent/playbook.md (sekcje to nagłówki '## '):
    - [cost-007] (h:2 s:0) treść wskazówki — dowód: EXP-001, runs/N3_cnn_m_a1_n300_s0

Curator (dowolny model) zwraca listę operacji JSON; ten skrypt je stosuje deterministycznie:
    {"op": "add",    "section": "Koszt i infrastruktura", "prefix": "cost", "text": "...", "evidence": "..."}
    {"op": "update", "id": "cost-007", "text": "...", "evidence": "..."}     # evidence opcjonalne
    {"op": "tag",    "id": "phys-003", "helpful": 1}                          # lub "harmful": 1
    {"op": "remove", "id": "exp-011", "reason": "..."}

Użycie:
    python agent/tools/playbook.py show [--section NAZWA]
    python agent/tools/playbook.py apply ops.json [--dry-run]
    python agent/tools/playbook.py prune [--min-harmful 2]     # usuwa wpisy z s > h i s >= próg
"""
import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

PLAYBOOK = Path(__file__).resolve().parents[1] / 'playbook.md'
LOG = Path(__file__).resolve().parents[1] / 'playbook_changes.jsonl'
ENTRY = re.compile(r'^- \[(?P<id>[a-z]+-\d{3})\] \(h:(?P<h>\d+) s:(?P<s>\d+)\) (?P<body>.*)$')
SEP = ' — dowód: '


def parse(text):
    """-> (preamble, [(section, [entry | raw line])]); entry = dict(id, h, s, text, evidence)."""
    pre, sections, cur = [], [], None
    for line in text.splitlines():
        if line.startswith('## '):
            cur = (line[3:].strip(), [])
            sections.append(cur)
            continue
        if cur is None:
            pre.append(line)
            continue
        m = ENTRY.match(line)
        if m:
            body = m['body']
            txt, ev = (body.split(SEP, 1) + [''])[:2] if SEP in body else (body, '')
            cur[1].append(dict(id=m['id'], h=int(m['h']), s=int(m['s']), text=txt.strip(), evidence=ev.strip()))
        else:
            cur[1].append(line)
    return pre, sections


def render(pre, sections):
    out = list(pre)
    for name, items in sections:
        out.append(f'## {name}')
        for it in items:
            if isinstance(it, dict):
                ev = f'{SEP}{it["evidence"]}' if it['evidence'] else ''
                out.append(f'- [{it["id"]}] (h:{it["h"]} s:{it["s"]}) {it["text"]}{ev}')
            else:
                out.append(it)
    return '\n'.join(out).rstrip('\n') + '\n'


def entries(sections):
    return {it['id']: it for _, items in sections for it in items if isinstance(it, dict)}


def _norm(s):
    return re.sub(r'\W+', ' ', s.lower()).strip()


def apply_ops(sections, ops):
    log, by_id = [], entries(sections)
    for op in ops:
        kind = op.get('op')
        if kind == 'add':
            text = op['text'].strip()
            dup = next((e for e in by_id.values() if _norm(e['text']) == _norm(text)), None)
            if dup:
                raise ValueError(f'add: duplikat {dup["id"]} — użyj update/tag')
            sec = next((s for s in sections if s[0] == op['section']), None)
            if sec is None:
                sec = (op['section'], [])
                sections.append(sec)
            prefix = op['prefix']
            n = max([int(i.split('-')[1]) for i in by_id if i.startswith(prefix + '-')] + [0]) + 1
            e = dict(id=f'{prefix}-{n:03d}', h=0, s=0, text=text, evidence=op.get('evidence', '').strip())
            items = sec[1]
            same = [k for k, it in enumerate(items) if isinstance(it, dict) and it['id'].startswith(prefix + '-')]
            last = max(same or [k for k, it in enumerate(items) if isinstance(it, dict)] or [len(items) - 1])
            items.insert(last + 1, e)
            by_id[e['id']] = e
            log.append(dict(op='add', id=e['id']))
        elif kind in ('update', 'tag', 'remove'):
            e = by_id.get(op['id'])
            if e is None:
                raise ValueError(f'{kind}: brak wpisu {op["id"]}')
            if kind == 'update':
                e['text'] = op['text'].strip()
                if 'evidence' in op:
                    e['evidence'] = op['evidence'].strip()
            elif kind == 'tag':
                e['h'] += int(op.get('helpful', 0))
                e['s'] += int(op.get('harmful', 0))
            else:
                for _, items in sections:
                    if e in items:
                        items.remove(e)
                del by_id[op['id']]
            log.append(dict(op=kind, id=op['id']))
        else:
            raise ValueError(f'nieznana operacja: {op}')
    return log


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('show'); s.add_argument('--section')
    a = sub.add_parser('apply'); a.add_argument('ops'); a.add_argument('--dry-run', action='store_true')
    a.add_argument('--source', default='', help='skąd delty (np. EXP-002), trafia do dziennika zmian')
    r = sub.add_parser('prune'); r.add_argument('--min-harmful', type=int, default=2)
    args = p.parse_args(argv)

    pre, sections = parse(PLAYBOOK.read_text())
    if args.cmd == 'show':
        for name, items in sections:
            if args.section and name != args.section:
                continue
            print(f'## {name}')
            for it in items:
                if isinstance(it, dict):
                    print(f'- [{it["id"]}] (h:{it["h"]} s:{it["s"]}) {it["text"]}')
        return
    if args.cmd == 'apply':
        ops = json.loads(Path(args.ops).read_text() if args.ops != '-' else sys.stdin.read())
        ops = ops['ops'] if isinstance(ops, dict) else ops
        log = apply_ops(sections, ops)
    else:
        bad = [e['id'] for e in entries(sections).values() if e['s'] > e['h'] and e['s'] >= args.min_harmful]
        log = apply_ops(sections, [dict(op='remove', id=i) for i in bad])
    new = render(pre, sections)
    for l in log:
        print(f'{l["op"]:6s} {l["id"]}')
    if getattr(args, 'dry_run', False):
        return
    PLAYBOOK.write_text(new)
    with LOG.open('a') as f:
        for l in log:
            f.write(json.dumps(dict(date=str(date.today()), source=getattr(args, 'source', ''), **l)) + '\n')


if __name__ == '__main__':
    main()

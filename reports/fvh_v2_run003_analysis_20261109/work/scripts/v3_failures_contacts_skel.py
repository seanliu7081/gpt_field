"""Print a compact skeleton of a JSON / first row of JSONL file (no payloads)."""
import json, sys

def skel(o, depth=0, maxdepth=6, maxlist=3, maxstr=80):
    ind = '  ' * depth
    if isinstance(o, dict):
        if depth >= maxdepth:
            return '{...%d keys}' % len(o)
        parts = []
        for k, v in o.items():
            parts.append('%s%s: %s' % (ind + '  ', k, skel(v, depth + 1, maxdepth, maxlist, maxstr)))
        return '{\n' + '\n'.join(parts) + '\n' + ind + '}'
    if isinstance(o, list):
        if not o:
            return '[]'
        if all(isinstance(x, (int, float, bool)) or x is None for x in o):
            if len(o) <= 8:
                return json.dumps(o)
            return '[num x%d: %s ...]' % (len(o), json.dumps(o[:4]))
        if depth >= maxdepth:
            return '[...%d items]' % len(o)
        parts = [skel(x, depth + 1, maxdepth, maxlist, maxstr) for x in o[:maxlist]]
        more = '' if len(o) <= maxlist else ' ...(+%d)' % (len(o) - maxlist)
        return '[len %d: ' % len(o) + ', '.join(parts) + more + ']'
    if isinstance(o, str):
        if len(o) > maxstr:
            return 'str(%d) %r...' % (len(o), o[:maxstr])
        return repr(o)
    return repr(o)

if __name__ == '__main__':
    path = sys.argv[1]
    maxdepth = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    row = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if path.endswith('.jsonl'):
        with open(path) as f:
            for i, line in enumerate(f):
                if i == row:
                    print(skel(json.loads(line), maxdepth=maxdepth))
                    break
    else:
        print(skel(json.load(open(path)), maxdepth=maxdepth))

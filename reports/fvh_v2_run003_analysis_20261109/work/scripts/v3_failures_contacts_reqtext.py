"""Extract text-only fields of a V3 model request/response (never prints images)."""
import json, sys, glob, os

def request_texts(path):
    d = json.load(open(path))
    out = {'instructions': d['payload'].get('instructions'), 'inputs': [], 'meta': d.get('request_meta')}
    for item in d['payload']['input']:
        c = item.get('content')
        if isinstance(c, str):
            out['inputs'].append({'role': item.get('role'), 'text': c})
        else:
            parts = []
            for p in c:
                t = p.get('type')
                if t in ('input_text', 'output_text', 'text'):
                    parts.append({'type': t, 'text': p.get('text')})
                else:
                    parts.append({'type': t, 'chars': len(json.dumps(p))})
            out['inputs'].append({'role': item.get('role'), 'parts': parts})
    return out

if __name__ == '__main__':
    path = sys.argv[1]
    maxc = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    r = request_texts(path)
    if len(sys.argv) > 3 and sys.argv[3] == 'instr':
        print(r['instructions'])
    for i, item in enumerate(r['inputs']):
        if 'text' in item:
            print('--- input', i, item['role'], 'len', len(item['text'])); print(item['text'][:maxc])
        else:
            for p in item['parts']:
                if 'text' in p:
                    print('--- input', i, item['role'], p['type'], 'len', len(p['text'])); print(p['text'][:maxc])
                else:
                    print('--- input', i, item['role'], p['type'], 'chars', p['chars'])

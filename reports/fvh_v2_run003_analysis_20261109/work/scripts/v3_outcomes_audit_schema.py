"""Print the key structure of a JSON file with truncated leaf values (no base64 payloads)."""
import json, sys

def show(o, depth=0, maxdepth=4, maxitems=40, prefix=""):
    ind = "  " * depth
    if isinstance(o, dict):
        if depth >= maxdepth:
            print(f"{ind}{prefix}{{dict {len(o)} keys: {list(o)[:12]}}}")
            return
        print(f"{ind}{prefix}{{")
        for i, (k, v) in enumerate(o.items()):
            if i >= maxitems:
                print(f"{ind}  ... {len(o)-maxitems} more keys")
                break
            show(v, depth + 1, maxdepth, maxitems, prefix=f"{k!r}: ")
        print(f"{ind}}}")
    elif isinstance(o, list):
        if not o:
            print(f"{ind}{prefix}[]")
        elif depth >= maxdepth:
            print(f"{ind}{prefix}[list len {len(o)}]")
        elif all(isinstance(x, (int, float, bool, type(None))) for x in o) and len(o) <= 12:
            print(f"{ind}{prefix}{o}")
        else:
            print(f"{ind}{prefix}[list len {len(o)}; first:")
            show(o[0], depth + 1, maxdepth, maxitems)
            print(f"{ind}]")
    elif isinstance(o, str):
        s = o if len(o) <= 160 else o[:160] + f"...<{len(o)} chars>"
        print(f"{ind}{prefix}{s!r}")
    else:
        print(f"{ind}{prefix}{o!r}")

if __name__ == "__main__":
    path = sys.argv[1]
    maxdepth = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if path.endswith(".jsonl"):
        idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        with open(path) as f:
            for i, line in enumerate(f):
                if i == idx:
                    show(json.loads(line), maxdepth=maxdepth)
                    break
    else:
        with open(path) as f:
            show(json.load(f), maxdepth=maxdepth)

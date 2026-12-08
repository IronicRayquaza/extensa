import sys, array, math
V = 248320
def load(p):
    a = array.array('f'); 
    with open(p, 'rb') as f: a.frombytes(f.read())
    return a
a, b = load(sys.argv[1]), load(sys.argv[2])
rows = len(a) // V
assert len(a) == len(b) and len(a) % V == 0, (len(a), len(b))
identical = a.tobytes() == b.tobytes()
top1 = 0; maxd = 0.0; ident_rows = 0
for r in range(rows):
    ra = a[r*V:(r+1)*V]; rb = b[r*V:(r+1)*V]
    if ra.tobytes() == rb.tobytes(): ident_rows += 1
    ia = max(range(V), key=ra.__getitem__); ib = max(range(V), key=rb.__getitem__)
    top1 += (ia == ib)
    d = max(abs(x - y) for x, y in zip(ra, rb)); maxd = max(maxd, d)
name = lambda p: p.rsplit('/', 1)[-1]
print(f"{name(sys.argv[1])} vs {name(sys.argv[2])}: rows={rows} bit-identical={identical} identical_rows={ident_rows}/{rows} "
      f"argmax_agree={top1}/{rows} max_abs_diff={maxd:.4g}")

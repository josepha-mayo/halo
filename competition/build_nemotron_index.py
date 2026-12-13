"""Rebuild the Nemotron index with Python and two arguments, tokenizer.json and output.idx."""
from pathlib import Path
import sys,json,re,hashlib,struct
src=Path(sys.argv[1]).read_bytes()
if hashlib.sha256(src).hexdigest()!="623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7":
    raise ValueError("Wrong tokenizer revision")
model=json.loads(src)['model']
v=model['vocab']
start=src.index(b'"vocab": {')+10
end=src.index(b'"merges": [',start)
offset=[None]*len(v)
for x in re.finditer(rb'^      ("(?:[^"\\]|\\.)*"): ([0-9]+),?$',src[start:end],re.M):
    token=json.loads(x[1])
    assert v[token]==int(x[2])
    offset[v[token]]=(start+x.start(1),start+x.end(1))
assert all(offset),(len(offset),offset.count(None))
edges=[]
for i,(a,b) in enumerate(model['merges']):
    edges.append((v[a],v[b],v[a+b]))
index=b''.join(struct.pack('<II',*row) for row in offset)+b''.join(struct.pack('<III',*row) for row in edges)
digest=hashlib.sha256(index).hexdigest()
if digest!="6e16c457407d1afd74575a65b8d466860cde7e61dcd4fb314c6edda89fba4348":
    raise ValueError("Unexpected index")
with Path(sys.argv[2]).open("xb") as output:
    output.write(index)
print(digest)

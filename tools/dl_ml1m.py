import urllib.request, os, ssl
os.makedirs('data_raw', exist_ok=True)
url='https://files.grouplens.org/datasets/movielens/ml-1m.zip'
ctx=ssl._create_unverified_context()
req=urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=120, context=ctx) as r, open('data_raw/ml-1m.zip','wb') as f:
    total=int(r.headers.get('Content-Length',0)); print('size',total, flush=True)
    n=0
    while True:
        chunk=r.read(1024*512)
        if not chunk: break
        f.write(chunk); n+=len(chunk)
print('done', n)

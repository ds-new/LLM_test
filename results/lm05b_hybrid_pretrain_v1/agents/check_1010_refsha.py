import os, glob, hashlib
# Integrity of the downloaded reference weights (red-team item 12 of the 10:10 review): compare each file's sha256 with the
# LFS oid that huggingface_hub stored at download time in .cache/huggingface/download/<file>.metadata (line 2 = etag).
R = '/root/autodl-tmp/models/refs/'
for d in sorted(glob.glob(R + '*/')):
    for f in sorted(glob.glob(d + '*.safetensors')):
        meta = os.path.join(d, '.cache', 'huggingface', 'download', os.path.basename(f) + '.metadata')
        lines = open(meta).read().split('\n') if os.path.exists(meta) else []
        h = hashlib.sha256()
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b''):
                h.update(chunk)
        etag = lines[1].strip() if len(lines) > 1 else 'n/a'
        print(os.path.basename(d.rstrip('/')), os.path.basename(f), 'sha256', h.hexdigest()[:16], '| metadata etag', etag[:16], '| match' if h.hexdigest() == etag else '| NO MATCH', '| commit in metadata', (lines[0].strip()[:12] if lines else 'n/a'), flush=True)

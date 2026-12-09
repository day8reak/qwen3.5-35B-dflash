"""Materialize original FileConstant bytes once across prefill and decode."""
from pathlib import Path
import fcntl
import hashlib
import os
import tempfile

def link_weight(source, target):
    import errno
    try:
        os.link(source,target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        target.symlink_to(source.resolve(strict=True))

def save(inputs, file_path, weight_name, used_weight_num):
    from collections import Counter
    import torch
    import numpy as np
    from host_weight_view import asset_dir
    root=asset_dir()
    pool=root/'export-files'
    pool.mkdir(exist_ok=True,mode=0o700)
    maps=[]
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split(None,5)
        if len(fields)!=6 or not fields[5].startswith(str(root)+'/'):
            continue
        start,end=(int(i,16) for i in fields[0].split('-'))
        maps.append((start,end,int(fields[2],16),Path(fields[5])))
    counts=Counter()
    saved=0
    for param in inputs:
        name=weight_name.get(id(param))
        if name is None:
            continue
        target=Path(file_path)/name.replace('.','_')
        assert param.device.type=='cpu' and param.is_contiguous() and not target.exists()
        raw=param.detach().reshape(-1).view(torch.uint8).numpy()
        length=param.numel()*param.element_size()
        assert raw.nbytes==length
        address=param.data_ptr()
        candidate=next((p for start,end,off,p in maps if start==address and off==0 and end>=address+length and p.is_file() and p.stat().st_size==length),None)
        block=8*1024*1024
        if candidate:
            # Private torch mappings may have copy-on-write pages. Compare all bytes before linking.
            with candidate.open('rb',buffering=0) as source:
                identical=all(np.array_equal(raw[i:i+block], np.frombuffer(source.read(block), dtype=np.uint8)) for i in range(0,length,block))
            if identical:
                link_weight(candidate,target)
                counts['mapped_bytes']+=length
                saved+=1
                continue
        digest=hashlib.sha256(memoryview(raw)).hexdigest()
        shared=pool/digest
        with (pool/(digest+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not shared.exists():
                with tempfile.NamedTemporaryFile(dir=pool,delete=False) as tmp:
                    try:
                        raw.tofile(tmp)
                        tmp.flush()
                        assert tmp.tell()==length
                        os.replace(tmp.name,shared)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)
            assert shared.stat().st_size==length
            link_weight(shared,target)
        counts['content_addressed_bytes']+=length
        saved+=1
    assert saved==used_weight_num, (saved,used_weight_num)
    print('Saved true FileConstant weights',saved,dict(counts),flush=True)

"""Model-derived, exact, source-only GPT-OSS packed raw-text preparation.

Standard Halo data/output formats. Nothing is created until the preparation
call, and all temporary compilation and model setup count towards that call.
If the host cannot compile/load the bundled source, revert to ordinary Halo.
"""
import ctypes as C
import hashlib
import logging
import os
import platform
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from tokenizers import pre_tokenizers,Regex
from halo.runtime.ranks import get_global_world_size
from halo.data.preprocessed.parquet_text_source import ParquetTextTable
from halo.data.preprocessed.parquet_page_batches import MappedTextParquet,independent_text_pages,decode_text_frame
from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS

logger=logging.getLogger(__name__)
TOKENIZER_SHA="0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"

def is_gptoss_tokenizer(tokenizer):
    src=(Path(tokenizer.name_or_path)/'tokenizer.json').read_bytes()
    if hashlib.sha256(src).hexdigest()!=TOKENIZER_SHA:return False
    object.__setattr__(tokenizer,'_direct_source',src)
    return True

def class_table(cps):
    s=''.join(map(chr,cps))
    t=np.zeros(len(cps),np.uint8)
    for val,cl in [(5,r'\p{Lu}\p{Lt}'),(6,r'\p{Ll}'),(7,r'\p{Lo}\p{Lm}'),(67,r'\p{M}'),(8,r'\p{N}'),(16,r'\s'),(32,r'\r\n')]:
        for _,(lo,hi) in pre_tokenizers.Split(Regex('['+cl+']+'),behavior='removed',invert=True).pre_tokenize_str(s):
            t[lo:hi]|=val
    return t

def build_library():
    source=Path(__file__).with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix="halo-text-provider-") as d:
        dll=Path(d)/"direct.so"
        subprocess.run(["gcc","-O2","-std=gnu11","-march=native","-shared","-fPIC",str(source),"-o",str(dll)],check=True,timeout=60,capture_output=True)
        lib=C.CDLL(str(dll))
    p=C.c_void_p;u=C.c_uint
    for name,args,restype in [('flatten_page',[p,u,u,u,p,p,u],C.c_int),('build',[p,p],p),('destroy',[p],None),('worker',[],p),('missing4',[p,u,p,p],C.c_int),('snapp',[p,u,p,u],C.c_int),('encode',[p,p,p,p,u,p,p,u,p],C.c_int),('pack',[p,p,u,u,p,p,p,p,u,u],C.c_int)]:
        f=getattr(lib,name);f.argtypes=args;f.restype=restype
    return lib

def prepared(source,workers):
    def load():
        c=np.zeros(0x110000,np.uint8)
        a=np.r_[0:55296,57344:65536]
        c[a]=class_table(a)
        return c
    with ThreadPoolExecutor(max_workers=1) as bg:
        f=bg.submit(build_library)
        table=load()
        lib=f.result()
    model=lib.build(source,table.ctypes.data)
    if not model:raise ValueError('unsupported tokenizer')
    return lib,model

def batches(lib,model,frames,decode,workers,cap):
    state=local()
    pool=[]
    def encode(frame):
        if not hasattr(state,'worker'):
            state.worker=lib.worker()
            if not state.worker:raise MemoryError
            pool.append(state.worker)
            state.extra=np.zeros(0x110000,np.uint8)
            state.added=np.empty(0x100000,np.uint32)
        a=decode(frame)
        if not pa.types.is_string(a.type) or a.null_count: raise ValueError('unexpected null or non-string row')
        a.validate(full=True)
        nb=len(a)
        offsets=np.frombuffer(a.buffers()[1],dtype=np.int32,count=nb+1,offset=a.offset*4)
        size=int(offsets[-1])
        if size>128*1024**2:raise ValueError('large frame')
        if len(a.buffers()[2]) >= size+16:
            data=np.frombuffer(a.buffers()[2],np.uint8,count=size+16)
        else:
            data=np.empty(size+16,np.uint8)
            data[:size]=np.frombuffer(a.buffers()[2],np.uint8,count=size)
            data[size:]=0
        extra=state.extra
        nz=lib.missing4(data.ctypes.data,size,extra.ctypes.data,state.added.ctypes.data)
        more=np.sort(state.added[:nz])
        if len(more):
            extra[more]=class_table(more)|128
        toks=np.empty(min(size+nb,nb*cap)+1100,np.int32)
        idx=np.empty(nb+1,np.int32)
        total=lib.encode(model,state.worker,data.ctypes.data,offsets.ctypes.data,nb,toks.ctypes.data,idx.ctypes.data,cap,extra.ctypes.data)
        if total<1 or total!=idx[-1]:raise ValueError('document unsupported by direct encoder')
        return toks[:total],idx
    try:
        if workers==1:
            return bounded_bfd(lib,map(encode,frames),cap)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results=list(executor.map(encode,frames))
    finally:
        for w in pool:lib.destroy(w)
    return results

def bounded_bfd(lib,encoded,cap):
    """Consume whole BFD windows before decoding later frames.

    The final fragments of one frame may share a window with the next.
    Avoid concatenating source tokens, and retain at most one partial
    window after emitting each full set of windows.
    """
    pending=[]
    npending=seen=0
    chunks=[]
    for ids,idx in encoded:
        n=len(idx)-1
        seen+=n
        take=((npending+n)//1000)*1000-npending
        if take>0:
            pending.append((ids[:int(idx[take])],idx[:take+1]))
            chunks.append(bfd(lib,pending,1,cap))
            pending=[]
            npending=0
        else:
            take=0
        if take<n:
            base=int(idx[take])
            pending.append((ids[base:],idx[take:]-base))
            npending+=n-take
    if pending:chunks.append(bfd(lib,pending,1,cap))
    if not chunks:raise ValueError('empty document stream')
    return pa.concat_tables(chunks),seen

def bfd(lib,results,workers,cap):
    """Gather directly from validated token slices into final Arrow storage.

    Input arrays stay alive until the last native gather returns. A window
    straddling page boundaries never concatenates its token data.
    """
    n=sum(len(offs)-1 for data,offs in results)
    width=sum(len(data) for data,offs in results)
    if n<=0 or width>=2**31 or n>=2**31:raise ValueError('Arrow offset limit')
    if any(ids.dtype!=np.int32 or not ids.flags.c_contiguous for ids,offs in results):raise ValueError('expected contiguous IDs')
    lengths=np.concatenate([np.diff(offs) for _,offs in results])
    if lengths.min()<1 or lengths.max()>cap or int(lengths.sum())!=width:raise ValueError('inconsistent document offsets')
    pointers=np.concatenate([ids.ctypes.data+offs[:-1].astype(np.uintp)*4 for ids,offs in results])
    if pointers.dtype!=np.uintp or pointers.itemsize!=C.sizeof(C.c_void_p):raise ValueError('pointer size')
    nblocks=(n+999)//1000
    span=(nblocks+workers-1)//workers
    starts=np.empty(n+1,np.int32)
    starts[0]=0
    np.cumsum(lengths,dtype='i4',out=starts[1:])
    def fill(begin):
        end=min(n,begin+span*1000)
        capacity=int(starts[end]-starts[begin])
        flat=np.empty(capacity,np.int32)
        idx=np.empty(end-begin+1,np.int32)
        splits=np.empty(end-begin,np.int32)
        boundaries=np.empty(end-begin+1,np.int32)
        rows=0
        for row in range(begin,end,1000):
            count=min(end-row,1000)
            pos=int(starts[row]-starts[begin])
            m=lib.pack(pointers.ctypes.data+row*pointers.itemsize,lengths.ctypes.data+row*4,
                       count,cap,flat.ctypes.data,idx.ctypes.data+rows*4,splits.ctypes.data,
                       boundaries.ctypes.data+rows*4,pos,row-begin)
            if not 0<m<=count:raise ValueError('invalid bin count')
            rows+=m
            if idx[rows]!=starts[row+count]-starts[begin] or boundaries[rows]!=row+count-begin:
                raise ValueError('invalid bin boundaries')
        return pa.table({'input_ids':pa.ListArray.from_arrays(idx[:rows+1],flat),
                         'seq_lengths':pa.ListArray.from_arrays(boundaries[:rows+1],splits)})
    if workers==1:return fill(0)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return pa.concat_tables(list(executor.map(fill,range(0,n,span*1000))))

def try_direct(dataset,tokenizer,config,workers):
    from halo.data.preprocessed.gptoss_deferred import DeferredGptOssTokenizer
    if (type(tokenizer) is not DeferredGptOssTokenizer or not tokenizer.is_deferred or get_global_world_size()!=1
        or not isinstance(dataset.data,ParquetTextTable) or dataset.data.source is None or dataset._indices is not None
        or dataset.format['type'] is not None or config.train_on_completions_only or config.reasoning_effort_field
        or platform.machine()!='x86_64' or workers<1 or _PACK_BATCH_ROWS!=1000):
        return None
    try:
        t0=time.perf_counter()
        with MappedTextParquet(dataset.data.source) as parquet:
            plan=independent_text_pages(parquet,config.text_field,workers)
            if plan is None:return None
            view,column,nullable,dictionary,frames=plan
            source=pa.py_buffer(view)
            def decode(frame):
                flat=all(page.encoding==0 and (not nullable or page.definition_rle) for page in frame)
                reserved=sum(page.expanded for page in frame)
                nb=sum(page.rows for page in frame)
                if flat and 0<reserved<=128*1024**2 and nb<=1_000_000:
                    arr=np.empty(reserved+16,np.uint8)
                    offsets=np.empty(nb+1,np.int32)
                    pos=row=0
                    raw=pa.allocate_buffer(max(p.expanded for p in frame))
                    for page in frame:
                        part=source.slice(page.payload,page.end-page.payload)
                        if lib.snapp(part.address,len(part),raw.address,page.expanded)!=0:
                            raise ValueError('invalid Snappy block')
                        pos=lib.flatten_page(raw.address,page.expanded,page.rows,int(nullable),arr.ctypes.data,offsets.ctypes.data+4*row,pos)
                        if pos<0:break
                        row+=page.rows
                    if pos>=0 and row==nb:
                        arr[pos:pos+16]=0
                        return pa.Array.from_buffers(pa.string(),nb,[None,pa.py_buffer(offsets),pa.py_buffer(arr)])
                return decode_text_frame(frame,source=source,column=column,nullable=nullable,dictionary=dictionary)
            lib,model=prepared(tokenizer._direct_source,workers)
            t1=time.perf_counter()
            try:
                encoded=batches(lib,model,frames,decode,workers,config.max_length)
            finally:
                lib.destroy(model)
        t2=time.perf_counter()
        if workers==1:
            packed,count=encoded
        else:
            count=sum(len(x[1])-1 for x in encoded)
            packed=bfd(lib,encoded,workers,config.max_length)
        if count!=len(dataset):raise ValueError('row count')
        t3=time.perf_counter()
        from datasets.fingerprint import Hasher
        fp=Hasher.hash(("raw-text-bfd-direct-v1",dataset._fingerprint,config.text_field,config.max_length,TOKENIZER_SHA))
        result=Dataset(packed,split='train',fingerprint=fp)
        result._direct_workers=workers
        logger.info('GPT-OSS exact direct: cold setup %.4fs, stream decode/encode/gather %.4fs, separate pack %.4fs, table %.4fs',t1-t0,t2-t1,t3-t2,time.perf_counter()-t3)
        return result
    except (OSError,ValueError,ArithmeticError,subprocess.SubprocessError,pa.ArrowException) as exc:
        logger.info('GPT-OSS direct unavailable, using standard preparation: %s',exc)
        return None

def save_direct(splits,out):
    """Native Arrow stream for the plain two-list train artifact only.

    File order and metadata use the same conventions as Datasets. This is
    called inside the normal local staging area; atomically publishing that
    area and writing the metadata stamp remain the responsibility of Halo.
    """
    if list(splits)!=['train'] or '://' in str(out):
        return False
    ds=splits['train']
    workers=getattr(ds,'_direct_workers',0)
    if workers<1 or ds._indices is not None or ds.format['type'] is not None or ds.split!='train':
        return False
    t=ds.data.table
    if (t.schema.names!=['input_ids','seq_lengths'] or any(c.type!=pa.list_(pa.int32()) for c in t.columns)
        or not t.schema.metadata or b'huggingface' not in t.schema.metadata):
        return False
    from dataclasses import asdict
    import json
    from datasets import config
    root=Path(out)
    folder=root/'train'
    folder.mkdir()
    n=max(1,min(workers,4,len(t)))
    files=[{'filename':f'data-{i:05d}-of-{n:05d}.arrow'} for i in range(n)]
    def write(i):
        q,r=divmod(len(t),n)
        local=t.slice(i*q+min(i,r),q+int(i<r))
        with pa.OSFile(str(folder/files[i]['filename']),'wb') as f:
            with pa.ipc.new_stream(f,t.schema) as stream:
                stream.write_table(local,max_chunksize=1000)
        return len(local)
    if n==1:
        count=write(0)
    else:
        with ThreadPoolExecutor(max_workers=n) as pool:
            count=sum(pool.map(write,range(n)))
    if count!=len(t):raise ValueError('incomplete Arrow stream')
    state={k:getattr(ds,k) for k in ('_fingerprint','_format_columns','_format_kwargs','_format_type','_output_all_columns')}
    state.update(_split=str(ds.split),_data_files=files)
    (folder/config.DATASET_STATE_JSON_FILENAME).write_text(json.dumps(state,indent=2,sort_keys=True),encoding='utf8')
    info=asdict(ds.info)
    (folder/config.DATASET_INFO_FILENAME).write_text(json.dumps({k:info[k] for k in sorted(info)},indent=2),encoding='utf8')
    (root/config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({'splits':['train']}),encoding='utf8')
    return True

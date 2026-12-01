"""Decode only the tensor/storage types used by the saved E01 sparse patches."""
import pickle,io,zipfile,collections,numpy as np
DT={'FloatStorage':'<f4','IntStorage':'<i4','CharStorage':'i1'}
class Reader(pickle.Unpickler):
 def __init__(self,z):
  self.z=z; self.prefix=z.namelist()[0].rsplit('/',1)[0]; self.cache={};super().__init__(io.BytesIO(z.read(self.prefix+'/data.pkl')))
 def find_class(self,m,n):
  if m=='torch' and n in DT:return DT[n]
  if m=='collections' and n=='OrderedDict':return collections.OrderedDict
  if m=='torch._utils' and n=='_rebuild_tensor_v2':return self.tensor
  raise ValueError((m,n))
 def persistent_load(self,p):
  kind,dtype,key,loc,num=p
  if kind!='storage':raise ValueError(kind)
  if key not in self.cache:self.cache[key]=np.frombuffer(self.z.read(self.prefix+'/data/'+key),dtype=dtype)
  assert len(self.cache[key])==num
  return self.cache[key]
 def tensor(self,storage,offset,size,stride,requires_grad,hooks,metadata=None):
  return np.ndarray(size,dtype=storage.dtype,buffer=storage,offset=offset*storage.itemsize,strides=tuple(x*storage.itemsize for x in stride)).copy()

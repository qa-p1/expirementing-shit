"""smaller files that still calculate in full precision: weights are kept as 8 bit numbers with one scale for every few neighbours (small layers: 16 bit), and turned back when the model loads.
usage: shrink.py IN.onnx OUT.onnx [8 or 16] [weights per scale] [layers under this many weights stay 16 bit]"""
import sys;import onnx,numpy as np;from onnx import numpy_helper as nh,helper as h,TensorProto as T
def shrink(src,dst,bits=8,G=32,small=40000):
    m=onnx.load(src);g=m.graph;new=[];keep=[]
    for i in g.initializer:
        n=int(np.prod(i.dims))
        if i.data_type!=T.FLOAT or n<256:keep.append(i);continue
        a=nh.to_array(i);x=i.name
        if bits==16 or n<small:keep.append(nh.from_array(a.astype(np.float16),x+'_h'));new.append(h.make_node('Cast',[x+'_h'],[x],to=T.FLOAT));continue
        f=a.reshape(-1);p=-n%G;f=np.concatenate([f,np.zeros(p,np.float32)]).reshape(-1,G);s=np.maximum(np.abs(f).max(1,keepdims=True),1e-6)/127;s=np.maximum(s.astype(np.float16),np.float16(6e-8)).astype(np.float32)
        q=np.round(f/s).clip(-127,127).astype(np.int8);keep+=[nh.from_array(q,x+'_q'),nh.from_array(s.astype(np.float16),x+'_s'),nh.from_array(np.array(a.shape,np.int64),x+'_d')]
        new+=[h.make_node('Cast',[x+'_q'],[x+'_1'],to=T.FLOAT),h.make_node('Cast',[x+'_s'],[x+'_2'],to=T.FLOAT),h.make_node('Mul',[x+'_1',x+'_2'],[x+'_3'])]
        if p:new+=[h.make_node('Reshape',[x+'_3',x+'_m'],[x+'_4']),h.make_node('Slice',[x+'_4',x+'_0',x+'_n'],[x+'_5'])];keep+=[nh.from_array(np.array([-1],np.int64),x+'_m'),nh.from_array(np.array([0],np.int64),x+'_0'),nh.from_array(np.array([n],np.int64),x+'_n')]
        new.append(h.make_node('Reshape',[x+('_5' if p else '_3'),x+'_d'],[x]))
    del g.initializer[:];g.initializer.extend(keep);old=list(g.node);del g.node[:];g.node.extend(new+old);onnx.checker.check_model(m);onnx.save(m,dst)
if __name__=='__main__':shrink(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))

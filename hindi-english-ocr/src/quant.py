"""which way of shrinking to 8 bits loses the least? usage: quant.py PREFIX VARIANT CAP"""
import sys,os,random;sys.path.insert(0,'src');import numpy as np,cv2,onnx,pyarrow.parquet as pq
from onnxruntime.quantization import quantize_static,QuantType,QuantFormat,CalibrationDataReader,CalibrationMethod;from onnxruntime.quantization.shape_inference import quant_pre_process
from shard import Reader;from ourrec import Our;from common import score
p,v,cap=sys.argv[1],sys.argv[2],int(sys.argv[3])
class C(CalibrationDataReader):
    def __init__(s,n):
        r=random.Random(3);Q=[Reader('data/shards/'+k) for k in('mozhi','gnhk','hiw_00','syn_000','iam_tr','wild_b_16','wild_b_10','gnhk')];x=[]
        while len(x)<n:
            q=r.choice(Q);im=q.img(r.randrange(len(q.t)));w=min(480,im.shape[1]//8*8)
            if w>=32: x.append({'x':((im[:,:w].astype(np.float32)/255-.5)/.5)[None,None]})
        s.i=iter(x)
    def get_next(s): return next(s.i,None)
import shutil;pre=p+f'_{v}_pre.onnx';shutil.copy(p+'_pre.onnx',pre)

m=onnx.load(pre);N=[n for n in m.graph.node if n.op_type in('Conv','MatMul','Gemm')];W={i.name:int(np.prod(i.dims)) for i in m.graph.initializer};sz=lambda n:sum(W.get(i,0) for i in n.input);small=[n.name for n in N if sz(n)<int(v.split('_x')[1])] if '_x' in v else [];o=f'{p}_{v}.onnx'
cal={'mm':CalibrationMethod.MinMax,'pc':CalibrationMethod.Percentile,'en':CalibrationMethod.Entropy}[v[:2]];ex={'CalibPercentile':99.99} if v[:2]=='pc' else {}
if v[:2]=='mm': ex=dict(CalibMovingAverage=True)
if v[2:3]=='s': ex['ActivationSymmetric']=True
quantize_static(pre,o,C(120 if v[:2]=='mm' else 48),quant_format=QuantFormat.QDQ,per_channel=True,weight_type=QuantType.QInt8,activation_type=QuantType.QInt8 if v[2:3]=='s' else QuantType.QUInt8,calibrate_method=cal,op_types_to_quantize=['Conv','MatMul','Gemm'],nodes_to_exclude=small+[n.name for n in m.graph.node if n.op_type=='Softmax'],extra_options=ex)
open(f'{p}_{v}.chars.txt','w',encoding='utf8').write(open(p+'.chars.txt',encoding='utf8').read());r=Our(o,1);z=[]
for s in('hand_hi_wild','print_hi_word','hand_en_wild'): t=pq.read_table(f'data/test/{s}.parquet').to_pydict();q=score([r(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0] for b in t['png'][:cap]],t['text'][:cap]);z.append(f"{s} {q['CER']}/{float(q['exact'])}")
print(v,f'{os.path.getsize(o)/1e6:.2f} MB, {len(small)} small layers kept full |',' | '.join(z),flush=True)

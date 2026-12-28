"""checkpoint -> ONNX (fp32) and int8. usage: export.py ckpt outprefix"""
import sys,os; sys.path.insert(0,'src'); ck,out=sys.argv[1:3]; sys.argv=sys.argv[:1]
import torch,train,numpy as np
z=torch.load(ck,map_location='cpu',weights_only=True); n=train.Net('models/'+os.environ.get('HF','PP-OCRv6_small_rec_st'),len(z['cs'])+1,train.deepof(z['ema'])); n.load_state_dict(z['ema']); n.eval()
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.n=n
    def forward(s,x): return s.n(x).softmax(-1)
torch.onnx.export(M(),(torch.zeros(1,1,48,320),),out+'.onnx',input_names=['x'],output_names=['p'],dynamic_axes={'x':{0:'b',3:'w'},'p':{0:'b',1:'t'}},opset_version=17,dynamo=False)
open(out+'.chars.txt','w',encoding='utf8').write(z['cs']+'\n')
from onnxruntime.quantization import quantize_dynamic,QuantType
print('fp32',round(os.path.getsize(out+'.onnx')/1e6,2),'MB')

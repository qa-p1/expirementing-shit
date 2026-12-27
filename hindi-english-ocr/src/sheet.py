import glob,random,cv2,numpy as np,json
fs=sorted(glob.glob('data/raw/wild/x/hindi/*.png')); fs=random.Random(11).sample(fs,300); json.dump(fs,open('data/wild_label/files.json','w'))
for s in range(5):
    S=np.full((12*112,5*300,3),255,np.uint8)
    for k,f in enumerate(fs[s*60:s*60+60]):
        im=cv2.imread(f); r=min(280/im.shape[1],84/im.shape[0],3); im=cv2.resize(im,None,fx=r,fy=r,interpolation=cv2.INTER_AREA if r<1 else cv2.INTER_CUBIC); y,x=(k//5)*112,(k%5)*300
        S[y+22:y+22+im.shape[0],x+6:x+6+im.shape[1]]=im; cv2.putText(S,str(s*60+k),(x+6,y+16),0,.5,(0,0,255),1); cv2.rectangle(S,(x,y),(x+299,y+111),(200,200,200),1)
    cv2.imwrite(f'data/wild_label/s{s}.png',S)

"""words of a clothing or grocery shop as ink pictures: real ones by 795 writers where they exist, the rest in many handwriting styles, bent and slanted. -> data/bank/words_shop_t.pkl"""
import sys,glob,os,random,pickle,re;sys.path.insert(0,'src');import numpy as np,cv2;from PIL import Image,ImageDraw,ImageFont;from shard import Reader
G='''korean jogger jeans jean shirt t-shirt tshirt pant pants trouser denim baggy cargo slim kurti kurta frock jacket hoodie ladies gents kids zip pocket whisker lycra wool saree textile garments brothers cotton blue black dark light white green red grey brown navy cream straight plain elastic half full bell bottom fit loose skirt top lower short girls boys baby size piece set cord print check lining button belt cut damage wash stone acid rough patch tone stretch silk dress suit wide leg parcel transport balance total amount paid cash advance less discount old bill order goods box bundle packet towel sheet sugar rice oil soap salt tea flour fancy plus umbrella ankle flare mom boyfriend hosiery legging plazo palazzo crop polo collar round neck printed knitted ribbed cuff bottoms cap socks'''.split()
U=['Pcs','Pcs','Pcs','pcs','Pc','Pc.','Ps','Pcs.','PCS','Mtr','Doz','Pair','Set']
F='''Kalam-Regular Kalam-Light OvertheRainbow CoveredByYourGrace LaBelleAurore Kristi-Regular GiveYouGlory NothingYouCouldDo HomemadeApple-Regular ReenieBeanie Caveat[wght] CaveatBrush-Regular ShadowsIntoLight ShadowsIntoLightTwo-Regular IndieFlower-Regular PatrickHand-Regular GloriaHallelujah Handlee-Regular Mansalva-Regular WaitingfortheSunrise JustAnotherHand-Regular JustMeAgainDownHere RockSalt-Regular Zeyada SueEllenFrancisco LovedbytheKing NanumPenScript-Regular Nanum GochiHand-Regular Schoolbell-Regular ArchitectsDaughter-Regular Sriracha-Regular MarckScript-Regular BadScript-Regular Merienda[wght] DawningofaNewDay HiMelody-Regular GamjaFlower-Regular Gaegu-Regular Gaegu-Light Dekko-Regular Allison-Regular Mali-Light Mali-Regular Itim-Regular Delius-Regular Neucha Pangolin-Regular Swanky CedarvilleCursive-Regular League Bilbo-Regular Vibur-Regular ComingSoon-Regular Condiment-Regular TheGirlNextDoor Short EdeSans Nerko Licorice-Regular Ruthie-Regular Sedgwick Yomogi-Regular PlaywriteIN[wght] PlaywriteUSModern[wght] PlaywriteGBS[wght] PlaywriteUSTrad[wght] PlaywriteDEGrund[wght] EduTASBeginner[wght] EduNSWACTFoundation[wght] EduSABeginner[wght] EduQLDBeginner[wght] EduVICWANTBeginner[wght] Oooh OoohBaby-Regular DrSugiyama-Regular MrDafoe-Regular Nanum LiuJianMaoCao-Regular ZhiMangXing-Regular LongCang-Regular Borel-Regular Gwendolyn-Regular Square Peg SquarePeg-Regular ReenieBeanie-Regular Caveat-Regular'''.split()
def bend(a,r):
    h,w=a.shape;a=cv2.copyMakeBorder(a,8,8,8,8,cv2.BORDER_CONSTANT);h,w=a.shape;n=np.random.RandomState(r.randrange(2**31));k=r.uniform(.5,2.6);dx=cv2.resize(n.normal(0,k,(3,max(2,w//22))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC);dy=cv2.resize(n.normal(0,k,(3,max(2,w//22))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC);s=r.uniform(-.25,.3);X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));a=cv2.remap(a,X+dx+s*(Y-h/2),Y+dy,cv2.INTER_LINEAR);p=cv2.findNonZero((a>90).astype(np.uint8))
    if p is None:return None
    x,y,w,h=cv2.boundingRect(p);return a[y:y+h,x:x+w]
def lower(f):
    """does this style have real small letters?"""
    g=ImageFont.truetype(f,60);n=0
    for a in 'aegrntd':
        z=[]
        for c in(a,a.upper()):
            b=g.getbbox(c);im=Image.new('L',(max(1,b[2]-b[0]),max(1,b[3]-b[1])));ImageDraw.Draw(im).text((-b[0],-b[1]),c,font=g,fill=255);z.append(cv2.resize(np.array(im),(32,32)).astype(float))
        n+=np.corrcoef(z[0].ravel(),z[1].ravel())[0,1]>.8
    return n<4
if __name__=='__main__':
    r=random.Random(11);P=[];FF={os.path.basename(f)[:-4]:f for f in glob.glob('data/fonts/**/*.ttf',recursive=True)};F=[FF[f] for f in F if f in FF and lower(FF[f])];print(len(F),'styles');S=set(G)|set('gross net cement brick paint pipe wire bread milk agency store shop road market near'.split())
    for s in sorted(glob.glob('data/shards/ssl_0?.npz')):
        q=Reader(s[:-4])
        for i,t in enumerate(q.t):
            if t.lower() in S:
                m=q.img(i);m=m if m.ndim==2 else m[...,0];bg=np.percentile(m,85);a=np.clip((bg-m)*(255/max(30,bg-np.percentile(m,3))),0,255).astype(np.uint8);a[a<40]=0;p=cv2.findNonZero((a>90).astype(np.uint8))
                if p is None:continue
                x,y,w,h=cv2.boundingRect(p);a=a[y:y+h,x:x+w];P.append((t,cv2.resize(a,(max(4,round(w*48/h)),48),interpolation=cv2.INTER_AREA)))
    print('real',len(P));L=G*22+U*90
    for t in L:
        t=r.choice([t,t.title(),t.title(),t.upper()]) if t in G else t;f=ImageFont.truetype(r.choice(F),64)
        try:
            b=f.getbbox(t);im=Image.new('L',(b[2]-b[0]+20,b[3]-b[1]+20));ImageDraw.Draw(im).text((10-b[0],10-b[1]),t,font=f,fill=255)
        except Exception:continue
        a=np.array(im);k=r.random();a=cv2.dilate(a,np.ones((2,2),np.uint8)) if k<.3 else a;a=bend(a,r)
        if a is None or a.shape[0]<12 or a.shape[1]<10:continue
        P.append((t,cv2.resize(a,(max(4,round(a.shape[1]*48/a.shape[0])),48),interpolation=cv2.INTER_AREA)))
    pickle.dump(P,open('data/bank/words_shop_t.pkl','wb'));print('all',len(P))

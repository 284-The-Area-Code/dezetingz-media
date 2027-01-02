import cv2,numpy as np,subprocess,zipfile,sys,os
zipfile.ZipFile('in/ov.zip').extractall('ov'); R=lambda n:cv2.imread(n,cv2.IMREAD_UNCHANGED)
W,H,FPS,DUR=1080,1920,30,13.0
def fit(im):
    h,w=im.shape[:2];s=H/h;nw=int(round(w*s));ox=(nw-W)//2
    return cv2.resize(im,(nw,H),interpolation=cv2.INTER_LANCZOS4)[:,ox:ox+W].copy(),s,ox
P=lambda p:np.array([p],np.int32)
a=cv2.imread('in/a.png');pl=cv2.imread('in/p.png');base=cv2.imread('in/b.png');h0,w0=a.shape[:2]
# ---- shot 1: Alton take as drawn: car along the road edge, facing right
cv2.ellipse(a,(680,1088),(9,16),12,0,360,(38,30,34),-1,cv2.LINE_AA);cv2.ellipse(a,(680,1088),(7,13),12,0,360,(168,164,166),-1,cv2.LINE_AA)
S1,sc,ox=fit(a)
card=cv2.resize(cv2.imread('ov/n_card.png'),(330,330),interpolation=cv2.INTER_AREA);Q=np.float32([(216,880),(306,863),(385,934),(312,975)])*sc-np.float32([ox,0])
T=cv2.getPerspectiveTransform(np.float32([[0,0],[330,0],[330,330],[0,330]]),Q)
ink=cv2.warpPerspective(np.clip(np.array([238,246,248],np.float32)-card,0,255).astype(np.float32),T,(W,H),flags=cv2.INTER_LINEAR)
wh=cv2.GaussianBlur((S1.min(2)>205).astype(np.float32),(0,0),.8)[...,None];S1=(S1-ink*wh).clip(0,255).astype(np.uint8)
# ---- the blocking car, cut from the street drawing, parked along the road edge across the yard mouth
c=base[625:795,175:500];C=cv2.resize(c,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC);C0=C.copy()
po=np.array([(8,82),(18,70),(52,56),(85,30),(110,15),(150,10),(232,11),(272,20),(284,40),(310,72),(312,118),(300,128),(290,142),(276,154),(254,154),(238,140),(85,140),(70,152),(48,154),(30,142),(12,130)],float)
q=lambda sx,sy,cy:(((po-[150,cy])*[sx,sy]+[150,cy])*4).astype(np.int32)
g=np.full(C.shape[:2],cv2.GC_BGD,np.uint8);cv2.fillPoly(g,[q(1.05,1.09,85)],cv2.GC_PR_FGD);cv2.fillPoly(g,[q(.82,.72,80)],cv2.GC_FGD)
cv2.grabCut(C,g,None,np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_MASK);fg=((g==1)|(g==3)).astype(np.uint8)
cv2.fillPoly(fg,P([(330,0),(545,0),(545,74),(470,112),(400,150),(345,188),(325,198)]),0);fg[460:500,:36]=0
H4=np.zeros_like(fg);cv2.fillPoly(H4,P([(60,380),(95,325),(150,314),(158,330),(140,370),(90,386)]),1);fg|=H4;cv2.fillPoly(fg,P([(600,110),(790,110),(790,130),(600,130)]),1)
fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)));n,l,st,_=cv2.connectedComponentsWithStats(fg);fg=(l==1+np.argmax(st[1:,4])).astype(np.uint8)
fg=(cv2.GaussianBlur(fg.astype(np.float32),(0,0),7)>.5).astype(np.uint8);C=C[:,::-1];fg=fg[:,::-1]
def park(im,cardon):
    im=im.astype(np.float32);S=1.8;k_=S*sc/4;w,h=int(1300*k_),int(680*k_);car=C.copy()
    if True:  # take the card out of the side window
        m=np.zeros(fg.shape,np.uint8);cv2.fillPoly(m,P([(1300-532,200),(1300-622,206),(1300-604,290),(1300-508,294)]),1);m=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.5)[...,None];car=(car*(1-m)+np.roll(car,(8,100),(0,1))*m).astype(np.uint8)
    if cardon:  # the card lies on the dashboard, seen through the windscreen, as in shot 1
        q_=P([(840,156),(900,173),(934,237),(870,226)]);car=np.ascontiguousarray(car);cv2.fillPoly(car,q_,(236,243,245),cv2.LINE_AA);cv2.polylines(car,q_,True,(52,40,44),4,cv2.LINE_AA)
        cv2.line(car,(862,181),(900,191),(70,45,30),6,cv2.LINE_AA);cv2.line(car,(876,204),(914,214),(50,40,190),6,cv2.LINE_AA)
    cr=cv2.resize(car,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32);cr=(cr+.9*(cr-cv2.GaussianBlur(cr,(0,0),2.2))).clip(0,255)
    al=cv2.resize(cv2.GaussianBlur(fg.astype(np.float32),(0,0),1.5),(w,h),interpolation=cv2.INTER_AREA);al=np.clip((al-.35)/.5,0,1)[...,None]
    X=int(350*sc-ox-w/2);Y=int(948*sc-625*k_)
    sh=np.zeros((H,W),np.float32);yb=Y+int(600*k_);cv2.ellipse(sh,(X+w//2,yb),(int(w*.5),int(h*.085)),0,0,360,1,-1);sh=cv2.GaussianBlur(sh,(0,0),9)[...,None]*.5
    u=np.zeros((H,W),np.float32);cv2.fillPoly(u,P([(X+int(x*k_),Y+int(y*k_)) for x,y in ((120,500),(1190,500),(1170,612),(150,612))]),1);sh=np.maximum(sh,cv2.GaussianBlur(u,(0,0),6)[...,None]*.78)
    im=im*(1-sh)+np.float32([62,42,48])*sh
    x0=max(X,0);x1=min(X+w,W);A=al[:,x0-X:x1-X];im[Y:Y+h,x0:x1]=im[Y:Y+h,x0:x1]*(1-A)+cr[:,x0-X:x1-X]*A
    return im.clip(0,255).astype(np.uint8)
# ---- shot 2, 5, 6
PL,_,_=fit(pl);S2=park(PL,True);S5,_,_=fit(cv2.imread('in/v.png'));S6,_,_=fit(cv2.imread('in/g.png'))
# ---- shot 3: Khalil, real app screen, dashboard card removed
k=cv2.imread('in/k.png');d=cv2.GaussianBlur(np.abs(k.astype(np.float32)-pl).max(2),(0,0),1);pf=(d>20).astype(np.uint8);pf=cv2.morphologyEx(pf,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
g=np.where(pf>0,cv2.GC_PR_FGD,cv2.GC_BGD).astype(np.uint8);body=P([(345,870),(430,830),(450,800),(560,800),(640,840),(700,900),(725,1070),(640,1090),(640,1340),(350,1340)])
cv2.fillPoly(g,body,cv2.GC_FGD);cv2.ellipse(g,(498,650),(72,110),0,0,360,cv2.GC_FGD,-1);cv2.rectangle(g,(174,722),(302,972),cv2.GC_FGD,-1);cv2.fillPoly(g,P([(200,985),(255,985),(250,1060),(330,1010),(290,1100),(200,1165),(165,1130),(175,1060)]),cv2.GC_FGD)
cv2.fillPoly(g,P([(180,620),(398,620),(396,690),(412,740),(430,784),(340,800),(314,800),(314,716),(296,708),(180,708),(168,716)]),cv2.GC_BGD)
g[g==cv2.GC_PR_FGD]=cv2.GC_PR_FGD;cv2.grabCut(k,g,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK)
kf=((g==1)|(g==3)).astype(np.uint8);kf=cv2.morphologyEx(kf,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8));n,l,st,_=cv2.connectedComponentsWithStats(kf);kf=(l==1+np.argmax(st[1:,4])).astype(np.uint8)
inv=1-kf;n,l,st,_=cv2.connectedComponentsWithStats(inv)
for z in range(1,n):
    if st[z,4]<700: kf[l==z]=1
scr=cv2.imread('ov/n_screen.png');gr=(k.min(2)>215).astype(np.uint8);n,l=cv2.connectedComponents(gr);mk=(l==l[850,250]).astype(np.uint8);x,y,w,h=cv2.boundingRect(mk);print('screen',x,y,w,h)
K,sc,ox=fit(k);kA=cv2.resize(kf.astype(np.float32),(int(round(w0*sc)),H),interpolation=cv2.INTER_CUBIC)[:,ox:ox+W];kA=np.clip((cv2.GaussianBlur(kA,(0,0),1)-.3)/.55,0,1)[...,None];K=(K*kA+park(PL,False)*(1-kA)).astype(np.uint8);mk=cv2.resize(mk*255,(int(round(w0*sc)),H),interpolation=cv2.INTER_LINEAR)[:,ox:ox+W];mk=cv2.GaussianBlur(cv2.dilate(mk,np.ones((3,3),np.uint8)),(0,0),1)[...,None]/255.
X0,Y0,w1,h1=int(x*sc-ox)-1,int(y*sc)-1,int(w*sc)+3,int(h*sc)+3;sc2=cv2.resize(scr[:int(804*h1/w1)],(w1,h1),interpolation=cv2.INTER_AREA)
lay=K.copy();lay[Y0:Y0+h1,X0:X0+w1]=sc2;S3=(lay*mk+K*(1-mk)).astype(np.uint8)
# ---- shot 4: the same screen, large, as in the Gate video
def rr(x0,y0,x1,y1,r,sp=4):
    z=np.zeros((H*sp//2,W*sp//2),np.uint8);f=sp/2;p=lambda v:int(v*f)
    cv2.rectangle(z,(p(x0+r),p(y0)),(p(x1-r),p(y1)),255,-1);cv2.rectangle(z,(p(x0),p(y0+r)),(p(x1),p(y1-r)),255,-1)
    for cx,cy in((x0+r,y0+r),(x1-r,y0+r),(x0+r,y1-r),(x1-r,y1-r)):cv2.circle(z,(p(cx),p(cy)),p(r),255,-1)
    return cv2.resize(z,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
B=cv2.GaussianBlur(S3,(0,0),18).astype(np.float32)*.58+np.float32([32,24,10])*.42
pw=620;ph=int(pw*1748/804);px=(W-pw)//2;py=440;bz=20
sd=cv2.GaussianBlur(rr(px-bz,py+20,px+pw+bz,min(py+ph+bz+40,H-1),92)[...,0],(0,0),36)[...,None]*.45;B=B*(1-sd)
o=rr(px-bz,py-bz,px+pw+bz,py+ph+bz,98);B=B*(1-o)+np.float32([18,13,11])*o
i_=rr(px,py,px+pw,py+ph,80);L=B.copy();L[py:py+ph,px:px+pw]=cv2.resize(scr,(pw,ph),interpolation=cv2.INTER_AREA);S4=(B*(1-i_)+L*i_).clip(0,255).astype(np.uint8)
END=cv2.imread('ov/n_end.png')
# ---- overlays
def put(im,ov,x,y):
    im=im.astype(np.float32);h,w=ov.shape[:2];x2,y2=min(W,x+w),min(H,y+h);a0=ov[:y2-y,:x2-x,3:4]/255.;im[y:y2,x:x2]=im[y:y2,x:x2]*(1-a0)+ov[:y2-y,:x2-x,:3]*a0;return im.clip(0,255).astype(np.uint8)
c0,c1,c2,c3=[R(f'ov/n_cap{i}.png') for i in range(4)];b0,b1=R('ov/n_bub0r.png'),R('ov/n_bub1.png');nt=R('ov/n_notif.png')
c2a,c2b=R('ov/n_cap2a.png'),R('ov/n_cap2b.png')
F1=put(put(S1,c0,0,190),b0,0,640)
F2=put(S2,c1,0,190)
F3=put(S3,c2a,0,190);F4=put(S4,c2b,0,190)
F5a=put(S5,nt,20,170);F5=put(put(F5a,b1,166,523),c3,0,1420)
seq=[(0,F1),(1.9,F2),(3.4,F3),(4.6,F4),(6.2,F5),(8.5,S6),(10,END)]
os.makedirs('out',exist_ok=True)
ff=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+lanczos,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','v.mp4'],stdin=subprocess.PIPE)
for i in range(int(DUR*FPS)): ff.stdin.write([f for t,f in seq if i/FPS>=t-1e-6][-1].tobytes())
ff.stdin.close();ff.wait()
cv2.imwrite('out/p1.png',np.hstack([cv2.resize(z,(540,960),interpolation=cv2.INTER_AREA) for z in (F1,F2,F3)]))
cv2.imwrite('out/p2.png',np.hstack([cv2.resize(z,(540,960),interpolation=cv2.INTER_AREA) for z in (F4,F5,S6,END)]))
cv2.imwrite('out/p3.png',F1[1060:1560]);cv2.imwrite('out/p4.png',F2[850:1450]);cv2.imwrite('out/p5.png',F3[700:1500])

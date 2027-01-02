import cv2,numpy as np,subprocess,zipfile,sys,os
zipfile.ZipFile('in/ov.zip').extractall('ov'); R=lambda n:cv2.imread(n,cv2.IMREAD_UNCHANGED)
W,H,FPS,DUR=1080,1920,30,13.0
def fit(im):
    h,w=im.shape[:2];s=H/h;nw=int(round(w*s));ox=(nw-W)//2
    return cv2.resize(im,(nw,H),interpolation=cv2.INTER_LANCZOS4)[:,ox:ox+W].copy(),s,ox
a=cv2.imread('in/a.png');pl=cv2.imread('in/p.png');h0,w0=a.shape[:2]
# ---- shot 1: mirrored take over the approved street
P=lambda p:np.array([p],np.int32);gen=np.zeros((h0,w0),np.uint8);core=gen.copy()
cv2.fillPoly(gen,P([(0,765),(120,765),(330,800),(440,870),(520,920),(690,1000),(745,1120),(725,1330),(0,1343)]),1)
cv2.fillPoly(gen,P([(320,860),(320,905),(520,900),(560,960),(560,1080),(690,1080),(700,760),(600,690),(560,590),(420,585),(390,700),(420,800),(500,850)]),1)
cv2.fillPoly(core,P([(0,790),(110,795),(110,860),(260,1000),(440,950),(560,1000),(700,1100),(700,1300),(0,1330)]),1)
cv2.ellipse(core,(470,690),(45,70),0,0,360,1,-1)
for q in ([(520,740),(620,740),(670,900),(590,915),(530,820)],[(590,955),(670,955),(665,1050),(580,1060)],[(120,840),(250,815),(420,930),(300,985)]): cv2.fillPoly(core,P(q),1)
ARM=P([(395,868),(421,865),(476,855),(481,834),(513,838),(496,883),(470,887),(395,886)]);cv2.fillPoly(core,ARM,1);cv2.fillPoly(gen,ARM,1)
g=np.full((h0,w0),cv2.GC_BGD,np.uint8);g[gen>0]=cv2.GC_PR_FGD;g[core>0]=cv2.GC_FGD
cv2.grabCut(a,g,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK)
fg=((g==1)|(g==3)).astype(np.uint8)
for q in ([(262,806),(345,806),(440,845),(436,859),(400,862),(385,866),(352,864)],[(395,706),(408,706),(428,748),(440,772),(400,775)],[(524,826),(534,826),(566,868),(576,932),(566,930)],[(600,728),(640,728),(640,764),(618,742)]): cv2.fillPoly(fg,P(q),0)
cv2.fillPoly(fg,P([(717,1176),(694,1248),(645,1291),(582,1312),(511,1326),(503,1344),(768,1344),(768,1176)]),0);cv2.fillPoly(fg,P([(517,842),(530,840),(553,850),(556,868),(552,885),(500,885)]),0);cv2.fillPoly(fg,P([(384,856),(409,856),(409,865),(384,865)]),0);cv2.fillPoly(fg,P([(400,888),(420,888),(418,893),(402,893)]),0);cv2.fillPoly(fg,P([(494,1324),(512,1326),(512,1344),(470,1344)]),0);cv2.fillPoly(fg,P([(440,1290),(494,1290),(492,1322),(479,1344),(440,1344)]),1);cv2.circle(fg,(369,1277),104,1,-1)
fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((4,4),np.uint8));n,l,s,_=cv2.connectedComponentsWithStats(fg);fg=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
a2=a.copy();cv2.ellipse(a2,(680,1088),(9,16),12,0,360,(38,30,34),-1,cv2.LINE_AA);cv2.ellipse(a2,(680,1088),(7,13),12,0,360,(168,164,166),-1,cv2.LINE_AA) # blank badge
al=cv2.GaussianBlur(fg.astype(np.float32),(0,0),.8);al=np.clip((al-.25)/.6,0,1)
M=np.float32([[1.2879,0,-2],[0,1.2879,-48.8]]);bg=cv2.warpAffine(pl,M,(w0,h0),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
am=a2[:,::-1].astype(np.float32);alm=al[:,::-1][...,None]
sh=np.zeros((h0,w0),np.float32);cv2.fillPoly(sh,P([(70,1250),(768,1250),(768,1344),(40,1344)]),1);sh=cv2.GaussianBlur(sh,(0,0),22)[...,None]*.45
bg=bg*(1-sh)+np.float32([70,45,50])*sh
s1=(bg*(1-alm)+am*alm).clip(0,255).astype(np.uint8)
S1,sc,ox=fit(s1)
card=cv2.imread('ov/n_card.png');card=cv2.resize(card,(330,330),interpolation=cv2.INTER_AREA);Q=np.float32([(461,862),(551,878),(455,975),(382,935)])*sc-np.float32([ox,0])
T=cv2.getPerspectiveTransform(np.float32([[0,0],[330,0],[330,330],[0,330]]),Q)
ink=cv2.warpPerspective(np.clip(np.array([248,246,238][::-1],np.float32)-card,0,255).astype(np.float32),T,(W,H),flags=cv2.INTER_LINEAR)
wh=cv2.GaussianBlur((S1.min(2)>205).astype(np.float32),(0,0),.8)[...,None]
S1=(S1-ink*wh).clip(0,255).astype(np.uint8)
# ---- shot 2, 5, 6
S2,_,_=fit(cv2.imread('in/b.png'));S5,_,_=fit(cv2.imread('in/v.png'));S6,_,_=fit(cv2.imread('in/g.png'))
# ---- shot 3: Khalil, real app screen, dashboard card removed
k=cv2.imread('in/k.png');m=np.zeros((h0,w0),np.float32);cv2.fillPoly(m,P([(303,699),(306,674),(331,675),(328,698)]),1);m=cv2.GaussianBlur(m,(0,0),.7)[...,None];k2=np.roll(k,(2,-25),(0,1));k=(k*(1-m)+k2*m).astype(np.uint8)
scr=cv2.imread('ov/n_screen.png');gr=(k.min(2)>215).astype(np.uint8);n,l=cv2.connectedComponents(gr);mk=(l==l[850,250]).astype(np.uint8);x,y,w,h=cv2.boundingRect(mk);print('screen',x,y,w,h)
K,sc,ox=fit(k);mk=cv2.resize(mk*255,(int(round(w0*sc)),H),interpolation=cv2.INTER_LINEAR)[:,ox:ox+W];mk=cv2.GaussianBlur(cv2.dilate(mk,np.ones((3,3),np.uint8)),(0,0),1)[...,None]/255.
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
c0,c1,c2,c3=[R(f'ov/n_cap{i}.png') for i in range(4)];b0,b1=R('ov/n_bub0.png'),R('ov/n_bub1.png');nt=R('ov/n_notif.png')
c2a,c2b=R('ov/n_cap2a.png'),R('ov/n_cap2b.png')
F1=put(put(S1,c0,0,190),b0,386,640)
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
cv2.imwrite('out/p3.png',F1[780:1920]);cv2.imwrite('out/p4.png',np.vstack([cv2.resize(F1[1120:1420,300:820],None,fx=2,fy=2),cv2.resize(F3[900:1420,150:670],None,fx=2,fy=2)]))

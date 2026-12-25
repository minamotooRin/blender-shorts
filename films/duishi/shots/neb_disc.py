"""银河系内的主曝光：从太阳附近几百光年一直拉远到整个银盘的一角，画面中心始终是太阳，银心在真实方向上。
大尺度的旋臂、尘埃和恒星密度取自 sims/gal_movie.py 的动力学模拟，画面宽过约五万光年后就是“银河”一段的那个银河；模拟分辨不出的细节由带细节限制的湍流补足。
近处的分子云（金牛、英仙、蛇夫、猎户……）放在真实坐标上。恒星场是分层的：每一层恒星的间距是上一层的两倍，拉远时暗星融进弥散光，亮星留下。"""
import numpy as np, cv2, taichi as ti
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from shortkit import lens; from shortkit.lens import C, bbody
from shortkit.tix import *; from rnoise import *
LY=9.4607e15; KPC=3261.56   # 光年/千秒差距
GC=(22659.,-14683.)          # 银心在画面里的位置（光年，右、上）
POS={'orion':(-1265.,86.),'taurus':(-335.,287.),'vela':(-593.,-723.),'crab':(-5430.,2928.),'carina':(-1978.,-7234.),'magnetar':(26780.,12125.),'sgrA':GC}
CLOUD=np.array([ # 近处分子云：x, y, 长半轴, 短半轴（光年）, 方位角（度）, 浓度
(-335,287,95,34,150,1.),(-545,745,90,38,118,.9),(332,-275,80,40,30,.9),(284,-387,110,30,125,.7),(-62,-594,90,45,20,.6),(391,-254,60,22,60,.7),(-938,1173,190,60,140,.9),(1413,-104,330,120,20,1.),(278,1141,260,110,165,.8),
(-1265,60,210,75,72,1.25),(-1235,235,150,80,95,1.1),(-1784,-2285,330,130,40,1.),(-2635,-39,240,95,110,.9),(980,760,260,60,35,.6),(-820,-420,240,50,60,.55),(620,-980,300,70,10,.6),(1900,900,420,130,65,.8),(-1700,900,320,90,15,.6)],np.float32)
ROT=0.
def smx(a,b,x): return float(lens.sm(a,b,x))
@ti.data_oriented
class Disc:
    def __init__(s,ctx,ss=1):
        s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.ss=ss; s.w,s.h=s.W*ss,s.H*ss; z=np.load(ctx.cache/'gal_movie.npz'); d,L,st,LS=z['d'][0].astype(np.float32),float(z['L']),z['star'][0].astype(np.float32),float(z['LS']); n=d.shape[0]; s.ctx=ctx; s.big=None; s.L,s.LS=L,LS
        ld=np.log(np.maximum(d,2e-3)); g0=gaussian_filter(ld,1.3*n/L); st=gaussian_filter(st,.16*st.shape[0]/LS)/(LS/st.shape[0])**2/1e3
        s.g=field(np.stack([ld,g0],-1),True); s.st=field(np.log(st+1e-4)); s.cl=field(CLOUD.reshape(-1,6)); s.im=ti.Vector.field(3,ti.f32,(s.h,s.w)); s.tr=ti.Vector.field(4,ti.f32,(s.h,s.w))
    @ti.kernel
    def _d(s,fw:ti.f32,T:ti.f32,near:ti.f32,cr:ti.f32,sr:ti.f32,gx:ti.f32,gy:ti.f32):
        n=s.g.shape[0]; m=s.st.shape[0]; px=fw/s.w
        for y,x in s.im:
            P=v2((x+.5)/s.w-.5,(s.h/2-y-.5)/s.w)*fw   # 光年，相对太阳
            wv=v2(fbm2l(P/1500.+v2(3.1,.2),41,px/1500.,9,.56),fbm2l(P/1500.+v2(.7,5.3),43,px/1500.,9,.56)); wl=v2(fbm2l(P/210.+v2(1.7,2.9)+v2(T*.004,0.),45,px/210.,8,.56),fbm2l(P/210.+v2(6.2,.4),47,px/210.,8,.56))
            Q=(P+wv*430.+wl*52.-v2(gx,gy))/3261.56; Q=v2(cr*Q[0]+sr*Q[1],-sr*Q[0]+cr*Q[1]); r=Q.norm()+1e-3; a=tex2c(s.g,Q[0]/s.L+.5,Q[1]/s.L+.5); con=ti.exp(a[0]-a[1]); gs=ti.exp(a[0]); st=ti.exp(tex2c(s.st,Q[0]/s.LS+.5,Q[1]/s.LS+.5))
            far=1-near; f1=ridge2(P/820.+wv*.9,51,8,.56); f2=ridge2(P/260.+wl*.9+wv,53,8,.57)
            # 近处的分子云：各自是一团拉长的湍流，密处抽成细丝
            c=0.
            for i in range(s.cl.shape[0]):
                o=v2(s.cl[i,0],s.cl[i,1]); e=rot2(P+wl*30.+wv*60.-o,-s.cl[i,4]*.0174533); c=ti.max(c,s.cl[i,5]*ti.exp(-((e[0]/s.cl[i,2])**2+(e[1]/s.cl[i,3])**2)*.8))
            f3=ridge2(P/62.+wl*1.6,55,7,.57); mist=.5+.5*fbm2l(P/330.+wl*.7,57,px/330.,9,.55); loc=c*(.18+1.35*f2*f2+1.0*f3*f3*sat(c*1.6))*1.5+.34*ss(.52,1.05,mist)*(.25+1.2*f2*f2)
            arm=ti.max(con-.6,0.); arm=ti.min(arm,3.2)*ti.min(gs*3.2,1.8)*(.12+1.35*f1*f1+.55*f2*f2)*1.15+.10*ti.exp(a[1])
            tau=mix(arm,ti.max(loc*1.25,arm*.35),near)*1.05
            sf=ti.pow(ti.max(con-1.02,0.),1.2)*ti.min(gs*2.4,1.5); clump=ti.exp(1.5*fbm2l(P/950.+wv*.6,61,px/950.,8,.6)-.35); ob=ti.max(fbm2l(P/300.+wl*.5,63,px/300.,7,.6),0.)
            warm=(.105*ti.pow(st,.82))*mix(.62,.045,near)+2.0*ti.exp(-ti.pow(r/.36,.75))+.42*ti.exp(-r/.95); tg=ti.exp(-r/5.5); wc=v3(1.16,.80,.46)*tg+v3(.90,.85,.84)*(1-tg)
            blue=.085*sf/(1+.35*sf*clump)*clump*(.3+1.1*ob*ob+.5*f1)*mix(1.,.30,near)+near*.007*ob
            hw,hd=worley2(P/540.+wv*.5,71); hr=(38.+75.*ti.abs(hw[2]-.5)*2.)*(1+.7*wl[0]); hq=hw[0]*540./hr; hon=ss(.70,.97,hw[2])*(1-far*.4); hm=hq*(1+.55*fbm2l(P/70.+wv*2.,75,px/70.,5,.6)); neb=hon*(ti.exp(-hm*hm*1.5)*.60+.30*ti.exp(-((hm-.85)/.34)**2))*(.12+1.7*f3*f3+.6*f2); nc=mix(v3(.78,.30,.27),v3(.36,.60,.78),ss(.35,1.0,1.15-hq))
            hz=ss(-.05,.75,fbm2l(P/700.+wv*.5,73,px/700.,8,.58))
            Tr=v3(ti.exp(-.62*tau),ti.exp(-1.0*tau),ti.exp(-1.6*tau)); F=.16
            lit=ti.pow(tau/(1.+tau),1.3)*(.20+.55*f2+.25*f3)       # 尘埃自己被星光照亮的红褐
            edge=ti.exp(-((tau-.55)/.35)**2)*sf*clump*(.2+f1)
            col=warm*wc*(F+(1-F)*Tr)+blue*v3(.46,.68,1.18)*(F+(1-F)*Tr)+lit*mix(v3(.085,.045,.024),v3(.115,.052,.026)*(.35+1.6*f2*f3)+v3(.018,.030,.046)*ti.exp(-tau*1.2),near)*(.40+1.8*ti.min(warm,.6)+.75*near)+edge*v3(.10,.055,.050)*far+neb*nc*.34*(.35+.65*Tr)+hz*v3(.013,.020,.034)*(.4+1.3*ob)*(.3+.7*Tr)
            s.im[y,x]=col+v3(.0016,.0021,.0036); s.tr[y,x]=v4(Tr[0],Tr[1],Tr[2],ti.min(.35+st*.35+sf*.5*clump,3.))
    def draw(s,w,T,stars=1.,gain=1.,rot=None):
        """w：画面宽（米）。返回线性光"""
        fw=w/LY; near=1-smx(np.log(1500),np.log(9000),np.log(fw)); a=np.radians(ROT if rot is None else rot); s._d(fw,T,near,np.cos(a),np.sin(a),*GC); o=s.im.to_numpy(); tr=s.tr.to_numpy(); o=lens.down(o,s.W,s.H); tr=lens.down(tr,s.W,s.H)
        mid=smx(np.log(1.6e19),np.log(5e19),np.log(w)); o=np.maximum(o-C(.0165,.0140,.0110)*mid,.0015)*(1+.25*mid)
        if stars>0:
            o=starfield(o,fw,tr,seed=7,gain=stars*(.55+1.5*near+.75*mid),K=s.K,near=near,dens=7+int(4*mid+.5),hi=.3+.7*near,smax=.55+.45*near)
            if mid>0: # 年轻星协：蓝白的星成团地撒在气体旁边
                d=tr[...,3]; h=cv2.GaussianBlur(np.clip(o[...,2]-.75*o[...,0],0,.05),(0,0),s.W*.006); t2=np.dstack([tr[...,:3]**.5,np.clip(h/.010,0,2.2)**1.6*np.clip(d,.3,1.5)]); o=starfield(o,fw,t2,seed=19,gain=1.9*mid*stars,K=s.K,dens=16,blue=1.,lo=-8.2,hi=-3.2,spk=False,front=.3); o+=C(.55,.75,1.10)*(np.clip(h/.010,0,2.)**2*.010*mid)[...,None]
        g=smx(np.log(1.2e20),np.log(2.3e20),np.log(w))
        if g>0: # 接上“银河”一段：同一个盘面，时间停在那一段开头
            if s.big is None:
                import galaxy; f=s.ctx.film; s.big=galaxy.make(s.ctx,f.key['galaxy']); s.ge=2**(galaxy.LOOK['galaxy']['ev']-.35)
            o=o*(1-g)+s.big.paint(-.5,w)*s.ge*g
        return o*gain
@njit(fastmath=True,cache=True)
def _cells(fw,ar,k,seed,n,out,cx,cy):
    """第 k 层：格子边长 2^k，每格 n 颗星；位置、光度、色温都由格子编号散列决定"""
    c=2.**k; i0=int(np.floor((cx-fw/2)/c)); i1=int(np.floor((cx+fw/2)/c)); j0=int(np.floor((cy-fw*ar/2)/c)); j1=int(np.floor((cy+fw*ar/2)/c)); q=0
    for j in range(j0,j1+1):
        for i in range(i0,i1+1):
            h=np.uint32(((i*73856093)^(j*19349663)^((k+64)*83492791)^(seed*2654435761))&0xffffffff)
            for m in range(n):
                v=[0.]*5
                for a in range(5):
                    h=np.uint32((h^(h>>np.uint32(16)))*np.uint32(0x45d9f3b)); h=np.uint32((h^(h>>np.uint32(16)))*np.uint32(0x45d9f3b)); h=np.uint32(h^(h>>np.uint32(16))); h=np.uint32(h+np.uint32(0x9e3779b9)); v[a]=(h&np.uint32(0xffffff))/16777216.
                if q<out.shape[0]:
                    out[q,0]=(i+v[0])*c; out[q,1]=(j+v[1])*c; out[q,2]=v[2]; out[q,3]=v[3]; out[q,4]=v[4]; q+=1
    return q
_buf=np.zeros((400000,5),np.float64)
TC=np.array([3000.,3400.,3900.,4500.,5300.,6200.,7600.,9500.,13000.,20000.]); CC=bbody(TC)
def starfield(o,fw,tr=None,seed=1,gain=1.,K=1.,near=0.,cx=0.,cy=0.,dens=4,spk=True,blue=.5,lo=-7.6,hi=1.,front=.45,smax=1.):
    """分层星场。fw 与 cx、cy 同单位；tr (H,W,4) 为尘埃透过率和恒星面密度。front：在尘埃前面的恒星比例"""
    H,W=o.shape[:2]; L=np.log2(fw); BX=[];BY=[];BC=[];BF=[]
    for k in range(int(np.floor(L+lo)),int(np.ceil(L+hi))+1):
        e=k-L; n=_cells(fw,H/W,k,seed,dens,_buf,cx,cy); b=_buf[:n]
        if n==0: continue
        fade=float(np.clip((e-lo)/1.4,0,1)); f=2.**(1.55*min(e,-.6))*fade*np.minimum(.22*b[:,2]**-1.1,6.)*70   # 间距越大的一层越亮
        X=(b[:,0]-cx)/fw*W+W/2; Y=H/2-(b[:,1]-cy)/fw*W; ii=np.clip(Y.astype(int),0,H-1); jj=np.clip(X.astype(int),0,W-1); ci=np.clip(1.+(b[:,3]**(1.05-.5*blue))*9,0,9.99).astype(int); c=CC[ci]*.72+.28
        if tr is not None:
            t=tr[ii,jj]; fr=(b[:,4]<front)[:,None]; c=np.where(fr,c*(.55+.45*t[:,:3]),c*t[:,:3]); f=f*np.clip(t[:,3],0,2.2)**.6
        f=f*gain; v=f>1e-3; X,Y,c,f=X[v],Y[v],c[v],f[v]; s=.62*max(K,.6); lens.stars(o,X,Y,c*(f*K*K)[:,None],s)
        q=f>2.2
        if q.any(): lens.stars(o,X[q],Y[q],c[q]*(f[q]*.40*K*K)[:,None],np.clip(1.9*K*(f[q]/5)**.18,.7,5*K)); lens.stars(o,X[q],Y[q],c[q]*(f[q]*.16*K*K)[:,None],np.clip(6*K*(f[q]/5)**.2,1.5,22*K))
        BX.append(X);BY.append(Y);BC.append(c);BF.append(f)
    if spk:
        X,Y,c,f=np.concatenate(BX),np.concatenate(BY),np.concatenate(BC),np.concatenate(BF); i=np.argsort(-f)[:18]; i=i[f[i]>9*gain]
        if len(i): lens.spikes(o,X[i],Y[i],c[i]*(f[i]*.030)[:,None],np.clip(W*.0055*(f[i]/20/gain)**.5*smax,1.5,W*.03),.75*max(K,.6))
    return o

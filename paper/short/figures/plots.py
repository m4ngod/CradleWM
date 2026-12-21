"""Rebuild vector plots directly from archived records. Requires NumPy and ReportLab."""
from mechanism import E,P,table,replay,np,csv
import reportlab,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.pdfmetrics import registerFont,stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor,Color
for name,file in [('v','Vera.ttf'),('b','VeraBd.ttf')]:
    registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/file)))
ink='#172C3B'; teal='#007668';rust='#B44821';gray='#546777';grid='#D3DFE5';wash='#E5F4F0';blue='#34558C'
def begin(name,h):
    global c
    c=Canvas(str(P/'source'/(name+'.pdf')),pagesize=(486,h),invariant=True)
    c.setAuthor('');c.setTitle(name)
def end():
    c.showPage();c.save()
def text(x,y,t,s=8.1,col=ink,b=False,a='l'):
    f='b' if b else 'v';c.setFont(f,s);c.setFillColor(HexColor(col))
    dx=stringWidth(t,f,s)*dict(l=0,r=1,c=.5)[a]
    assert x-dx>=-.3 and x-dx+stringWidth(t,f,s)<486.5,(x,y,t)
    c.drawString(x-dx,y,t)
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
def line(x,y,X,Y,col=grid,w=.5,dash=()):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(dash);c.line(x,y,X,Y);c.setDash([])
def dot(x,y,col,r=2.1,kind='o',hollow=False):
    c.setLineWidth(.92);c.setStrokeColor(HexColor(col));c.setFillColor(HexColor('#FFFFFF' if hollow else col))
    if kind=='o':c.circle(x,y,r,stroke=1,fill=1)
    elif kind=='s':c.rect(x-r*.85,y-r*.85,r*1.7,r*1.7,stroke=1,fill=1)
    else:
        p=c.beginPath();p.moveTo(x-r*1.2,y);p.lineTo(x,y+r*1.2);p.lineTo(x+r*1.2,y);p.lineTo(x,y-r*1.2);p.close();c.drawPath(p,stroke=1,fill=1)
def curve(xs,ys,col,w=1.2,dash=()):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(dash)
    p=c.beginPath();p.moveTo(xs[0],ys[0])
    for x,y in zip(xs[1:],ys[1:]):p.lineTo(x,y)
    c.drawPath(p,stroke=1,fill=0);c.setDash([])
def head(x,y,l,t):
    text(x,y,l,9.3,teal,True);text(x+14,y,t,9,ink,True)
def case(r):
    begin('experiment',128)
    head(0,116,'A','Two action histories')
    head(169,116,'B','Response gap')
    head(333,116,'C','New instrument')
    line(160,3,160,124);line(324,3,324,124)
    x=np.arange(8)*16.5+27
    box(x[5]-8,20,49.5,71,wash)
    for j in range(2):
        y=79-j*38
        text(0,y-2,'u'+str(j+1),7.7,gray,True)
        line(19,y,x[-1]+8,y,gray,.4)
        for k,col in enumerate([blue,rust]):
            a=r['x'][k,:,j]
            curve(x,y+a*15,col,1.4 if k==0 else 1.15,[3,1.6] if k else [])
            for i in range(5):dot(x[i],y+a[i]*15,col,1.55,'o' if not k else 's',not k)
        curve(x[5:],y+r['x'][0,5:,j]*15,teal,1.65)
        for i in range(5,8):dot(x[i],y+r['x'][0,i,j]*15,teal,1.6)
    for i,xx in enumerate(x):text(xx,9,str(i+1),7.6,teal if i>=5 else gray,False,'c')
    for x0,col,t in [(22,blue,'Path 1'),(65,rust,'Path 2'),(107,teal,'Shared')]:
        line(x0-2,102,x0+7,102,col,1.5,[3,1.3] if col==rust else []);text(x0+9,99,t,7.1,col)
    styles=[(gray,'s',True),(teal,'o',False),(rust,'d',False)]
    for i,(col,k,h) in enumerate(styles):
        x0=[177,211,250][i]
        dot(x0,102,col,1.8,k,h);text(x0+5,99,['Old','New','Measured'][i],7.3,col)
    x=np.array([194,235,273])
    for i in range(4):
        y=24+i*21;line(185,y,283,y);text(179,y-2.5,str(i),7.2,gray,False,'r')
    for key,(col,k,h),dy in zip(['p','q','o'],styles,[0,3,-6]):
        a=np.linalg.norm(r[key],axis=1)
        curve(x,24+21*a,col,1.3,[2.6,1.8] if h else [])
        for xx,t in zip(x,a):dot(xx,24+21*t,col,2.05,k,h)
        text(286,22+21*a[-1]+dy,'%.3f'%a[-1],7.45,col,True)
    for xx,i in zip(x,[6,7,8]):text(xx,9,'Step '+str(i),7.5,gray,False,'c')
    z=next(t for t in table('scores') if t['setting']=='c7' and t['acq']=='1' and t['role']=='R')
    for j,(nm,tag,color) in enumerate([('Old record','before8',gray),('Relearn rule','forced8',blue),('Reuse rule','active8',teal)]):
        y=95-31*j;v=float(z[tag]);text(334,y,nm,8,color,j==2);text(482,y,'%.4f'%v,8,color,True,'r')
        box(334,y-11,148,6,'#EEF2F4');box(334,y-11,148*v/.3,6,color)
    text(334,6,'Terminal MAE on 512 new paths',7.6,gray)
    end()
def hidden(r):
    begin('magnet',136)
    head(0,125,'A','Two histories, one learned update')
    head(256,125,'B','All 4,096 held-out time points')
    line(245,5,245,132)
    box(157,20,80,80,wash)
    x=26.5+27.1*np.arange(8)
    for a in [-.6,0,.6]:
        y=60+a*61;line(22,y,237,y,gray if a==0 else grid);text(18,y-2.6,'%.1f'%a if a else '0',7.5,gray,False,'r')
    for i,xx in enumerate(x):text(xx,8,str(i+1),7.6,gray,False,'c')
    for j,col in enumerate((blue,rust)):
        curve(x,60+61*r['m'][j],col,1.5)
        for xx,t in zip(x,60+61*r['m'][j]):dot(xx,t,col,1.65)
        curve(x,60+61*r['pair'][j],col,1,[3.5,1.6])
        for xx,t in zip(x,60+61*r['pair'][j]):dot(xx,t,col,1.85,'s',True)
    line(5,110,18,110,ink,1.4);dot(11.5,110,ink,1.65);text(23,107,'True moment',7.9)
    line(94,110,109,110,ink,1,[3,1.3]);dot(101.5,110,ink,1.8,'s',True);text(114,107,'Mapped state',7.9)
    text(197,107,'Shared',7.7,teal,True,'c')
    # A bin contains all path-times in the same narrow range of true moment.
    x0=280;dx=197
    y0=22;dy=80
    xx=lambda t:x0+dx*(t+.8)/1.6
    yy=lambda t:y0+dy*(t+.8)/2.
    for j in (-.8,0,.8):
        line(xx(j),y0,xx(j),y0+dy)
        text(xx(j),11,'%.1f'%j if j else '0',7.2,gray,False,'c')
    for j in (-.8,0,.8,1.2):
        line(x0,yy(j),x0+dx,yy(j))
        text(275,yy(j)-2.3,'%.1f'%j if j else '0',7.3,gray,False,'r')
    a=r['true'].flatten();b=r['pred'].flatten()
    assert a.min()>-.8 and a.max()<.8 and b.min()>-.8 and b.max()<1.2
    c.saveState();c.setFillAlpha(.19);c.setFillColor(HexColor(teal))
    for u,v in zip(xx(a),yy(b)):c.circle(u,v,.82,stroke=0,fill=1)
    c.restoreState()
    line(xx(-.8),yy(-.8),xx(.8),yy(.8),ink,1.05,[3,2])
    text(x0,108,'Mapped state',7.9,gray)
    text(476,108,'R² = %.3f'%r['r2'],8.6,teal,True,'r')
    text(379,2,'True magnetic moment',7.6,gray,False,'c')
    end()
def policies():
    begin('policies',126)
    raw=list(csv.DictReader((Path(__file__).parent/'replay.csv').open(encoding='utf8')))
    for index,key in enumerate(['signal','R']):
        x0=65+index*217
        m=np.array([[float(r[key+'_'+k])for k in ['active','random','cover']]for r in raw]).reshape(24,3,3).mean(1)
        d=(m[:,0,None]-m[:,1:])*(1 if not index else -1)
        lim=[(-.16,2.40),(-.007,.04)][index];width=196
        xx=lambda v:x0+width*(v-lim[0])/(lim[1]-lim[0])
        head(x0,115,'AB'[index],['Increase in history effect','Reduction in later MAE'][index])
        for tick in ([0,.5,1,1.5,2] if not index else [0,.01,.02,.03,.04]):
            x=xx(tick);line(x,16,x,106,gray if tick==0 else grid,.8 if tick==0 else .45)
            text(x,5,('%g'%tick),7.5,gray,False,'c')
        for j,n in enumerate(['Dispenser','Harvester','Magnetic']):
            y0=91-30*j
            if not index:text(0,y0-2,n,8.3,ink,True)
            if j<2:line(x0,y0-14.8,x0+width,y0-14.8)
            for i in range(8):
                a,b=xx(d[j*8+i])
                y=y0+(3.5-i)*3.15
                line(a,y,b,y,'#9AAFB9',.6)
                dot(a,y,teal,1.13,'o')
                dot(b,y,rust,1.18,'s',True)
    end()
def compare():
    begin('matched',103)
    scores=table('scores')
    styles=[('active','CradleWM',teal,'o'),('jepa','JEPA',blue,'s'),('comet','COMET',rust,'d'),('sysid','System ID',gray,'o')]
    for j,(k,t,col,mark) in enumerate(styles):
        x=[72,176,258,351][j]
        dot(x,96,col,2.25,mark,j==3);text(x+6,93,t,8.1,col,True)
    for j,c0 in enumerate('abc'):
        x0=29+j*156
        text(x0+65,78,['Dispenser','Harvester','Magnetic'][j],8.7,ink,True,'c')
        for tick in [.1,.2,.3,.4]:
            y=12+tick*149
            line(x0-6,y,x0+134,y)
            if not j:text(17,y-2.6,'%.1f'%tick,7.5,gray,False,'r')
        for i in range(8):
            x=x0+i*18
            text(x,4,str(i),7.4,gray,False,'c')
            z=[r for r in scores if r['setting']==c0+str(i) and r['role'] in 'SRD']
            assert len(z)==9
            means=[np.mean([float(r[k+'8'])for r in z])for k,_,_,_ in styles]
            line(x,12+min(means)*149,x,12+max(means)*149,'#B9CAD0',.65)
            for l,(_,_,col,mark) in enumerate(styles):
                dot(x+[-2.7,-.9,.9,2.7][l],12+149*means[l],col,1.8,mark,l==3)
    end()
if __name__=='__main__':
    (P/'source').mkdir(exist_ok=True)
    example=replay(E/'records/c7_1.json')['active']
    case(example);hidden(example);policies();compare()

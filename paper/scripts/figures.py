"""Draw the three vector figures from archived plot data and aggregate tables."""
import json,csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

base=Path(__file__).resolve().parents[1]
fig=base/'source'
data=base/'evidence'
p=json.loads((data/'plots.json').read_text('utf8'))
def init(name,w,h):
    global c,H
    c=Canvas(str(fig/(name+'.pdf')),pagesize=(w,h),invariant=1)
    c.setTitle(name);c.setAuthor('Yuhang Yang')
    H=h
ink='#142B42'; muted='#435870'; coral='#A13B15';teal='#006B60';blue='#305C8C';light='#DAE2E7';fog='#F0F4F7'
def text(x,y,v,s=8,col=ink,b=False,align='l',maxw=None):
    v=str(v);font='Helvetica-Bold' if b else 'Helvetica'
    if maxw:assert stringWidth(v,font,s)<maxw,(v,stringWidth(v,font,s),maxw)
    c.setFont(font,s);c.setFillColor(HexColor(col))
    {'l':c.drawString,'m':c.drawCentredString,'r':c.drawRightString}[align](x,H-y,v)
def path(points,col=muted,sw=.7,dash=None):
    c.saveState();c.setStrokeColor(HexColor(col));c.setLineWidth(sw);c.setLineJoin(1)
    if dash:c.setDash(dash)
    q=c.beginPath()
    for i,(x,y) in enumerate(points):(q.lineTo if i else q.moveTo)(x,H-y)
    c.drawPath(q);c.restoreState()
def line(x,y,a,d,col=muted,sw=.6,dash=None):path([(x,y),(a,d)],col,sw,dash)
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def point(x,y,col,r=2):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,fill=1,stroke=0)
def save():c.showPage();c.save()
init('revision',488,140)
for x,w,i,head,n,desc in [
(0,113,'1','Diagnose','36 fit + 12 check','Best old forecast'),
(124,123,'2','Propose','Refit on all 48','Rank by fitted risk'),
(258,112,'3','Review','16 new contrasts','Compare frozen fits'),
(381,107,'4','Deploy','256 unseen tests','Or plan six actions')]:
    box(x,0,w,51,fog)
    box(x,0,w,2,teal if i in '23' else ink)
    text(x+7,15,i,8,teal,True);text(x+20,15,head,9.3,ink,True)
    text(x+7,30,n,8.2,ink,maxw=w-10);text(x+7,42,desc,8.1,muted,maxw=w-10)
    if i!='4':
        a=x+w
        path([(a+1,25),(a+9,25)],muted,.9);path([(a+6,22),(a+9,25),(a+6,28)],muted,.9)
text(0,67,'What can change?',9,ink,True)
line(103,64,488,64,light,.65)
for i,(k,q,r) in enumerate([
    ('Operation','Which signal should pass through a new curve?','Fit the curve inside a weighted sum.'),
    ('Direction','Which channels drive the response together?','Learn a mixture of three channels.'),
    ('Memory','Which part of a single channel matters now?','Learn a weight for each of eight steps.')]):
    y=83+i*20
    text(0,y,k,8.6,teal,True);text(68,y,q,8.4,ink,maxw=222);text(302,y,r,8.3,muted,maxw=186)
    line(0,y+7,488,y+7,light)
save()
init('functions',488,119)
for j,(a,b) in enumerate(p['shape']):
    x=123*j+13;w=101
    text(x,10,['Wave','Snap','Notch','Relay'][j],9,ink,True)
    v=2 if max(abs(u) for u in a+b)<1.98 else 3
    Y=lambda u:49-u*29/v
    for value in [v,0,-v]:
        line(x,Y(value),x+w,Y(value),light if value else '#99AAB8')
        text(x-3,Y(value)+2.4,value,7,muted,align='r')
    for i,l in enumerate(['-1','0','1']):text(x+w*i/2,90,l,7.5,muted,align='m')
    for vals,col,sw,dash in [(a,blue,2.3,None),(b,coral,1.3,[3,2])]:
        path([(x+w*k/(len(vals)-1),Y(u)) for k,u in enumerate(vals)],col,sw,dash)
text(0,110,'Standardized response vs. local input',8.1,muted)
line(191,107,211,107,blue,2.1);text(217,110,'Simulator',8.1,ink)
line(292,107,312,107,coral,1.3,[3,2]);text(319,110,'Fitted from whole histories',8.1,ink)
save()
init('outcomes',488,212)
with (data/'stage10'/'frontier_pairs.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['reference']=='gp' and r['law'] not in ('stable','all')]
assert len(rows)==12
text(0,10,'A   Prediction gain by response law (mm)',9,ink,True)
text(264,10,'B   Remaining distance to goal (mm)',9,ink,True)
text(0,23,'Kernel better',7.4,coral)
text(236,23,'Full model better',7.4,teal,align='r')
X=lambda v:53+(v+.78)*58
for val in [-.5,0,.5,1,1.5,2,2.25]:
    if val==2.25:continue
    line(X(val),29,X(val),184,light if val else muted,.5 if val else .85)
    text(X(val),195,'%g'%val,7.5,muted,align='m')
for i,r in enumerate(rows):
    y=34+i*12.5+(4 if i>=3 else 0)+(4 if i>=8 else 0)
    if i in (3,8):line(0,y-8,231,y-8,light)
    text(0,y+2.6,r['law'].replace('cubic_drive','cubic').capitalize(),7.9,ink)
    v,a,b=[-float(r[k]) for k in ('delta','high','low')]
    col=teal if v>0 else coral if v<0 else muted
    line(X(a),y,X(b),y,col,1.1)
    point(X(v),y,col,2.3)
text(130,208,'Reviewed kernel MAE minus full MAE',7.6,muted,align='m')
line(247,3,247,209,light)
X=lambda i:280+i*31.8
Y=lambda v:181-20*v
for v in range(7):
    line(280,Y(v),471,Y(v),light);text(273,Y(v)+2,v,7.3,muted,align='r')
for i in range(7):text(X(i),195,i,7.5,muted,align='m')
for k,name,col,sw,dash,xx,yy in [
 ('v9','Program',coral,1.25,[4,2],267,27),('gp','Reviewed kernel',blue,1.1,[1,1.5],361,27),
 ('simulator','Simulator',muted,1.1,[5,2,1,2],361,42),('full','Full model',teal,1.8,None,267,42)]:
    line(xx,yy-2,xx+16,yy-2,col,sw,dash);text(xx+20,yy,name,7.8,ink)
    q=[(X(i),Y(v)) for i,v in enumerate(p['path'][k])]
    path(q,col,sw,dash)
    if k=='full':
        for a,b in q:point(a,b,col,1.9)
text(376,208,'Decisions executed',7.6,muted,align='m')
save()

from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import csv
root=Path(__file__).resolve().parents[1]
with (root/'../../research/stage23/results/main/probes.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
c=Canvas(str(root/'source/challenge23.pdf'),pagesize=(488,126),invariant=1)
c.setTitle('Mechanism identification and model selection')
c.setAuthor('Research figures')
ink='#182b38'; grid='#cad3da'; t='#036957'; o='#ad4425'; g='#596685'
def label(x,y,s,size=8,b=False,col=ink,align='l'):
    c.setFillColor(HexColor(col));c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    {'l':c.drawString,'c':c.drawCentredString,'r':c.drawRightString}[align](x,y,str(s))
def line(a,b,x,y,col=grid,w=.45):
    c.setLineWidth(w);c.setStrokeColor(HexColor(col));c.line(a,b,x,y)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
def mark(x,y,i):
    v=[t,g,o][i];c.setFillColor(HexColor(v))
    if not i:c.circle(x,y,2.75,fill=1,stroke=0)
    if i==1:rect(x-2.05,y-2.05,4.1,4.1,v)
    if i==2:
        a=c.beginPath();a.moveTo(x,y+3);a.lineTo(x+3,y-2);a.lineTo(x-3,y-2);a.close()
        c.drawPath(a,fill=1,stroke=0)
label(1,116,'A    Identifying a known mechanism',10,True)
label(253,116,'B    Switching between two fallible models',10,True)
line(244,2,244,123)
for i,(x,k) in enumerate(zip([8,70,136],['Active','Random','Coverage'])):
    mark(x,102,i);label(x+6,99,k)
for x,k,h in [(255,'Correction',t),(330,'Small difference',grid),(424,'Reversal',o)]:
    rect(x,99,7,7,h);label(x+11,99,k)
for j in range(6):
    x=71+30.4*j
    line(x,23,x,91);label(x,13,str(j*10),7,align='c')
label(147,2,'Misclassification rate (%)',7.8,align='c')
for j,(n,z) in enumerate(zip(['Buoy','Detector','Drivetrain','Queue','All'],[3,6,9,12,0])):
    y=85-14*j
    label(1,y-2.7,n,8.1,j==4)
    pts=[71+152*float(r['dual_error'])/.5 for r in rows[z:z+3]]
    line(min(pts),y,max(pts),y,'#9eaab2',.85)
    for m,x in enumerate(pts):mark(x,y,m)
for i,r in enumerate(rows[:3]):
    y=80-23*i
    label(253,y-2.6,['Active','Random','Coverage'][i],8.2,not i)
    a,b,d=(int(r[k]) for k in ['correct','switch','wrong'])
    x=302
    for j,(v,h) in enumerate(zip([a,b-a-d,d],[t,grid,o])):
        w=v*2.43
        rect(x,y-6.4,w,12.8,h)
        label(x+w/2,y-2.7,v,8,True,ink if j==1 else '#ffffff','c')
        x+=w
    label(x+5,y-2.8,b,8,True)
label(391,10,'Number of switches in 192 decisions',7.8,align='c')
c.showPage();c.save()

"""Draw one point per primary hybrid, retaining all rejections and losses."""
from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
root = Path(__file__).resolve().parents[1]
source = root/'../../research/stage20/results/main/scores.csv'
if not source.exists():
    source = root.parent/'results/main/scores.csv'
with source.open(encoding='utf8', newline='') as fp:
    values = {(v['panel'],v['role'],int(v['stream'][1:])): v for v in csv.DictReader(fp)
              if v['condition']=='three' and v['mix']=='1'}
assert len(values)==64
c=Canvas(str(root/'source/pair_gain.pdf'),pagesize=(488,144),invariant=True)
c.setTitle('Change in terminal prediction error for every hybrid')
c.setAuthor('Research figures')
navy,teal,rust,gray,light=['#172E45','#007468','#B4440B','#597082','#CFD9DF']
def label(x,y,words,b=False,sz=8,align='center',ink=navy):
    c.setFillColor(HexColor(ink)); c.setFont('Helvetica-Bold' if b else 'Helvetica',sz)
    {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[align](x,y,words)
def line(x,y,x2,y2,ink=gray,w=.5):
    c.setLineWidth(w); c.setStrokeColor(HexColor(ink));c.line(x,y,x2,y2)
def point(x,y,t):
    c.setLineWidth(.9)
    c.setStrokeColor(HexColor([gray,teal,rust,navy][t]))
    c.setFillColor(HexColor(['#ffffff',teal,rust,navy][t]))
    if t==2:
        p=c.beginPath();p.moveTo(x,y+2.5);p.lineTo(x-2.4,y-2);p.lineTo(x+2.4,y-2);p.close()
        c.drawPath(p,stroke=1,fill=1)
    elif t==3:c.rect(x-2.15,y-2.15,4.3,4.3,stroke=1,fill=1)
    else:c.circle(x,y,1.85 if t else 1.65,stroke=1,fill=1)
for k,x,s in [(1,31,'Correct pair only (28)'),(3,154,'Strict success (2)'),(2,277,'Wrong driver (8)'),(0,365,'Declined pairing (26)')]:
    point(x,7,k);label(x+6,4.3,s,False,8,'left')
for j,(g,title) in enumerate(zip('efgh',['Mechanical','Heat exchange','Electrical','Hydraulic'])):
    left=28+116*j
    label(left+54,134,title,True,9.4)
    for val in [-.15,-.1,-.05,0,.05,.1]:
        y=79+312*val
        line(left,y,left+108,y,light if val else gray,.35 if val else .7)
        if not j:label(24,y-2.5,('%+.2f'%val) if val else '0',False,7.7,'right',gray)
    c.setDash(1.3,1.5);line(left+54,31,left+54,123,gray,.38);c.setDash()
    for m,tag in enumerate(['ab','cd']):
        label(left+27+54*m,19,tag.upper(),True,8.4)
        for idx in range(8):
            v=values[g,tag,idx];gain=float(v['gain'])
            assert -.15 < gain < .13
            t=3 if int(v['strict']) else 1 if int(v['correct']) else 2 if int(v['used']) else 0
            x=left+4.8+idx*6.34+54*m;y=79+gain*312
            if t:line(x,79,x,y,teal if t==1 else rust if t==2 else navy,.8)
            point(x,y,t)
            if t==3:label(x,y+5,v['stream'],True,7.8)
c.showPage();c.save()

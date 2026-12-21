"""Plot matched changes in the physical interface with original sources supplied."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from csv import DictReader
from statistics import mean

top = Path(__file__).resolve().parents[1]
f = top / '../../research/stage20/results/probes.csv'
if not f.exists():
    f = top.parent / 'results/probes.csv'
with f.open(encoding='utf8', newline='') as fp:
    data=[r for r in DictReader(fp) if r['role']=='cd']
assert len(data)==len(set(r['stream'] for r in data))==32
c=Canvas(str(top/'source/interface_pairs.pdf'),pagesize=(486,135),invariant=True)
c.setAuthor('Research figures')
c.setTitle('Changing the physical interface')
navy='#172E45'
def label(x,y,txt,size=8,b=False,align='center',color=navy):
    c.setFillColor(HexColor(color)); c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[align](x,y,txt)
def line(x,y,x1,y1,color,width):
    c.setLineWidth(width);c.setStrokeColor(HexColor(color));c.line(x,y,x1,y1)
def pt(val):return 18+val*79
for s,col,title,l,r in [(0,'#A13B11','Direct transplant','plain_raw','true_raw'),(1,'#006D61','Four-parameter alignment','plain_bridge','true_bridge')]:
    x=60+239*s;w=138
    label(x+w/2,123,title,10,True)
    for k in range(5):
        y=pt(.3*k)
        label(x-37,y-2.6,'%.1f'%(.3*k),8,False,'right','#455C70')
        line(x-32,y,x+w+32,y,'#D4DCE0',.45)
    pairs=sorted([(float(row[l]),float(row[r])) for row in data])
    assert sum(b>a for a,b in pairs)==[31,20][s]
    for a,b in pairs:
        line(x,pt(a),x+w,pt(b),'#8EA2B0',.55)
    a,b=[mean(z) for z in zip(*pairs)]
    line(x,pt(a),x+w,pt(b),col,2.4)
    for xx,v in [(x,a),(x+w,b)]:
        c.setFillColor(HexColor(col)); c.circle(xx,pt(v),2.9,stroke=0,fill=1)
    label(x-5,pt(a)-2.6,'%.4f'%a,8.1,True,'right',col)
    label(x+w+5,pt(b)-2.6,'%.4f'%b,8.1,True,'left',col)
    label(x,5,'Bypass',8.6,True);label(x+w,5,'Mixing',8.6,True)
c.showPage();c.save()

"""Render the recorded impulse responses, using ReportLab's vector PDF backend."""
from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab
fonts=Path(reportlab.__file__).resolve().parent/"fonts"
pdfmetrics.registerFont(TTFont("Regular",str(fonts/"Vera.ttf")))
pdfmetrics.registerFont(TTFont("Strong",str(fonts/"VeraBd.ttf")))
p=Path(__file__).resolve().parent
with (p/"trace.csv").open() as f:
    data={(r["tag"],int(r["probe"]),int(r["step"])):r for r in csv.DictReader(f)}
c=Canvas(str(p.parent/"source/pulse.pdf"),pagesize=(490,156),invariant=1)
c.setTitle("Two probes of a flexure following the same pulse")
c.setAuthor(" ")
ink="#203549";gray="#536373";guide="#D5DFE4";zero="#9AAAB3"
cols=("#007469","#BB4B18")
def tx(x,y,t,n=8,font="Helvetica",color=ink,mode="mid"):
    c.setFillColor(HexColor(color));c.setFont("Strong" if "Bold" in font else "Regular",n*.95)
    {"mid":c.drawCentredString,"left":c.drawString,"right":c.drawRightString}[mode](x,y,t)
def line(x,y,x2,y2,color,width):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.line(x,y,x2,y2)
def mark(x,y,j):
    c.setFillColor(HexColor(cols[j]));c.setStrokeColor(HexColor("#ffffff"));c.setLineWidth(.45)
    if j:c.rect(x-1.75,y-1.75,3.5,3.5,stroke=1,fill=1)
    else:c.circle(x,y,2,stroke=1,fill=1)
for k,(tag,label) in enumerate([("keep","Unchanged"),("law","New dynamics"),("state","New initial state"),("sensor","New gain, probe 1")]):
    x=25+118*k
    xx=lambda t:x+t*(105/12)
    yy=lambda v:81.5+v*10.4
    tx(x+52,139,label,9,"Helvetica-Bold")
    for h in [-4,-2,0,2,4]:
        line(x,yy(h),x+105,yy(h),zero if h==0 else guide,.7 if h==0 else .42)
        if k==0:tx(x-5,yy(h)-2.8,str(h),8,color=gray,mode="right")
    for t in [0,4,8,12]:
        tx(xx(t),27,str(t),8,color=gray)
    for j in range(2):
        series=[data[tag,j,t] for t in range(13)]
        for a,b in zip(series,series[1:]):
            line(xx(int(a["step"])),yy(float(a["simulator"])),xx(int(b["step"])),yy(float(b["simulator"])),cols[j],1.23)
        for r in series:mark(xx(int(r["step"])),yy(float(r["prediction"])),j)
for x,j in ((33,0),(125,1)):
    line(x,9,x+20,9,cols[j],1.3);mark(x+10,9,j)
    tx(x+25,6,"Probe "+str(j+1),8.3,mode="left")
tx(215,6,"Lines: simulator     Markers: forecast",8.3,mode="left")
tx(478,6,"Step after reset",8.3,color=gray,mode="right")
c.showPage();c.save()


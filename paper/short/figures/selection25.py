"""Build the mixed-destination figure from published aggregates with ReportLab."""
import json
from pathlib import Path
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.pdfmetrics import registerFont,stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root=Path(__file__).resolve().parents[3]
data=root/'research/stage25'
means=json.loads((data/'replication.json').read_text('utf8'))['means']['abc']
audit=json.loads((data/'diagnosis.json').read_text('utf8'))
for f,n in [('v','Vera.ttf'),('b','VeraBd.ttf')]:
    registerFont(TTFont(f,str(Path(reportlab.__file__).parent/'fonts'/n)))
c=Canvas(str(root/'paper/short/source/selection25.pdf'),pagesize=(486,127),invariant=True)
c.setTitle('Adopting six of twelve proposals');c.setAuthor('')
ink='#172C3B';teal='#007668';rust='#B44821';muted='#536977';grid='#D3DFE5';blue='#34558C'
def text(x,y,s,size=8,col=ink,b=False,align='l'):
    font='b' if b else 'v'
    a=x-stringWidth(s,font,size)*dict(l=0,r=1,c=.5)[align]
    assert a>=-.01 and a+stringWidth(s,font,size)<486.1
    c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(a,y,s)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
text(1,115,'A   Harm among adopted rules',10,ink,True)
text(252,115,'B   Where the adopted rules went',10,ink,True)
rect(239,1,.6,124,grid)
for i,(k,label) in enumerate([('coin','Blind subset'),('prior','Calibration only'),('random','Random pair'),
                            ('cover','Coverage'),('legacy','History contrast'),('active','Representative')]):
    h=200*means['M_'+k+'_harm']
    y=96-i*17.7
    color=rust if i==0 else (teal if i>=4 else muted)
    text(1,y,label,8.25)
    rect(86,y-.5,104,7.1,'#EDF1F3')
    rect(86,y-.5,h*2.45,7.1,color)
    text(229,y,f'{h:.2f}%',8.35,color,True,'r')
for i,(lab,color) in enumerate([('New sensors',teal),('New mechanism',blue)]):
    x=253+i*113
    rect(x,94.5,7,7,color);text(x+10,95,lab,8.1)
for i,(lab,t) in enumerate([('Blind subset',.5),('Representative pair',audit['quota_accept_R'][0])]):
    y=61-43*i
    text(253,y+13,lab,8)
    for f,l,col in [(t,0,teal),(1-t,t,blue)]:
        x=253+225*l
        rect(x,y-7,225*f,16,col)
        text(x+112.5*f,y-1.6,f'{100*f:.1f}%',7.1 if f<.2 else 8.2,'#FFFFFF',True,'c')
c.showPage();c.save()

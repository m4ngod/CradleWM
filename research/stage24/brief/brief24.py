"""Chinese Stage 24 report. Run with ReportLab, Windows Microsoft YaHei and ../results."""
import csv, re
from pathlib import Path
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as C
P=Path(__file__).resolve().parent
def rows(file):
    with (P.parent/'results'/(file+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
summary={(d['families'],d['role']):d for d in rows('summary')}
main={(d['roles'],d['vs']):d for d in rows('primary')}
score=rows('scores');diag=rows('diagnosis')
def val(f,r,k):return float(summary[f,r][k])
def mac(f,k):return mean(val(f,r,k) for r in 'SRD')
def cases(d):
    return {(a['setting'],a['acq']) for a in d if a['role']=='R' and a['full']=='1'}
assert cases(score)=={('c5','0'),('c7','1')}
assert cases(rows('sensitivity'))==cases(score)|{('c3','1')}
assert all(d['cold8']==d['before8'] for d in score if d['role']=='R')
assert all(int(val('abc','R',k))==v for k,v in zip(['loop','strict','full'],[25,22,2]))
assert all(int(val(f,'R','strict'))==v for f,v in zip('abc',[0,0,22]))
for a,name in (('n','msyh'),('b','msyhbd')):
    pm.registerFont(TTFont(a,'C:/Windows/Fonts/'+name+'.ttc'))
c=Canvas(str(P/'CradleWM-Stage24-Research-ZH.pdf'),pagesize=(600,848),invariant=True)
c.setTitle('CradleWM 第 24 阶段｜一次纠正如何改善下一次预测')
c.setAuthor('CradleWM')
ink='#132E46';grey='#536C7C';teal='#007569';body='#233F50';light='#E2F3EE';line='#D5E1E7';warm='#AB4F29';mist='#F1F5F7'
def rect(x,y,w,h,col):
    c.setFillColor(C(col));c.rect(x,848-y-h,w,h,stroke=0,fill=1)
def tx(x,y,s,n=10,b=0,col=body,r=0):
    face='b' if b else 'n';w=pm.stringWidth(s,face,n)
    if r:x-=w
    assert x>17 and x+w<582,(s,x,x+w)
    c.setFont(face,n);c.setFillColor(C(col));c.drawString(x,848-y,s)
def para(y,s,lim,x=44,w=510,n=11,dy=19,col=body):
    t=''
    for ch in re.findall(r'[a-zA-Z0-9.−%–/+-]+|.',s):
        if pm.stringWidth(t+ch,'n',n)>w and ch not in '。？、，）”：；':
            tx(x,y,t,n,0,col);y+=dy;t=''
        t+=ch
    tx(x,y,t,n,0,col)
    assert y<=lim,(s,y,lim)
def head(i,word,t,intro):
    c.bookmarkPage('p'+str(i));c.addOutlineEntry(t,'p'+str(i))
    rect(0,0,600,5,teal)
    tx(44,38,'CradleWM    /    第 24 阶段研究简报',10,1,teal)
    tx(556,38,word,10,0,grey,1)
    rect(44,51,512,1,line);tx(44,95,t,23,1,ink)
    para(125,intro,166,n=11.4,dy=19)
    rect(44,795,512,1,line);tx(44,818,'2026.12.21     /     内部合成实验     /     24 组设置，每组 3 次独立采集',9,0,grey)
    tx(556,818,'0%d    /    04'%i,9,1,teal,1)
def title(y,s):
    rect(44,y-11,3,14,teal);tx(56,y,s,13,1,ink)
def table(y,w,head,content,mark=0,h=28):
    assert sum(w)==512
    for i,line0 in enumerate([head]+content):
        x=44;bold=i==mark or i==0
        rect(x,y,512,h,ink if i==0 else light if i==mark else mist if i%2==0 else '#FFFFFF')
        for j,(v,a) in enumerate(zip(line0,w)):
            n=9.6 if i==0 else 10.1
            assert pm.stringWidth(v,'b' if bold else 'n',n)<a-9,(v,a)
            tx(x+a-8 if j else x+8,y+h/2+3.5,v,n,bold,'#FFFFFF' if i==0 else teal if bold else body,j)
            x+=a
        y+=h
    rect(44,y,512,.6,line)
def note(y,s):
    para(y,s,781,n=9.4,dy=15,col=grey)
def block(y,h,t,s):
    rect(44,y,512,h,light);tx(57,y+22,t,11.5,1,teal)
    para(y+44,s,y+h-8,x=57,w=484,n=10.6,dy=17)
def fmt(v):return f'{float(v):.5f}'
def interval(d):return f"[{float(d['low']):+.5f}, {float(d['high']):+.5f}]".replace('-','−')
names=['谷物分配器','能量采集器','磁执行器']
head(1,'01   /   记忆的后续价值','一次纠正，能否改善下一次预测？','能。只换传感器时，CradleWM 用三条新轨迹校准已验证规则的读数，第 8 步平均绝对误差下降 25.83%。绝对降幅的校正区间为 0.03995 至 0.06905。')
rect(44,170,512,90,ink)
for i,(v,s) in enumerate([('25.83%','换传感器后误差降幅'),('25 / 72','纠正后形成有效闭环'),('6 / 8','磁系统三次均严格通过')]):
    x=58+i*171
    if i:rect(x-14,186,1,57,'#425B6B')
    tx(x,210,v,23,1,'#FFFFFF');tx(x,238,s,10,0,'#D5ECE8')
title(297,'从同一条记忆出发，分别改变三个条件')
para(323,'模型在源设备 S 上观察 12 条轨迹，再自选两条检验新预测。保存的规则随后分别用于三个独立任务。各任务都从源设备的同一份记忆开始，彼此看不到对方的观测结果。',368)
table(375,[165,93,87,83,84],['后续任务','保留旧记录','检验后写入','有效闭环','严格复用'],[[t,fmt(val('abc',r,'before8')),fmt(val('abc',r,'active8')),str(int(val('abc',r,'loop'))),str(int(val('abc',r,'strict')))] for r,t in zip('RDX',['R   只改变传感器','D   改变动力学与传感器','X   换成另一类设备'])],1,31)
note(519,'每行 72 次采集。误差取 512 条新轨迹的第 8 步，五个通道等权，越低越好。D 和 X 各有一次复用使误差增大，同时达到 0.05 和 10% 两项幅度门槛。')
title(581,'为什么把写入和选实验分开检验')
para(608,'固定后续任务，只替换源设备保存的记录。为了检验主动选择实验的贡献，另两种策略也各选两条轨迹。换传感器后，随机选择的误差为 0.16211，优先覆盖不同动作的误差为 0.15595。',651)
block(671,99,'已验证记忆有用，尚待验证主动选取的额外价值','换传感器后，保留旧记录与禁用记录按设计等价。写入后的误差从 0.20471 降至 0.15183。直接写入未经检验的新方案为 0.15022。主动策略对随机与覆盖的优势区间均跨越零。')
c.showPage()
head(2,'02   /   逐层检验','磁系统给出了可重复的闭环','在 8 组磁执行器设置中，模型每次都通过检验并保存了新规则。换传感器后，24 次采集全部形成有效闭环，其中 22 次还通过了更严格的复用和隐藏状态检验。')
title(181,'换传感器后，哪类设备获得了改善？')
for xx,col,s in [(335,'#A2B6C3','保留旧记录'),(446,teal,'检验后写入')]:
    rect(xx,202,12,8,col);tx(xx+17,210,s,9.5,0,grey)
for i,f in enumerate('abc'):
    y=230+i*51;tx(45,y+18,names[i],10.8,1,ink)
    for j,(k,col) in enumerate([('before8','#A2B6C3'),('active8',teal)]):
        value=val(f,'R',k);width=326*value/.28
        rect(139,y+16*j,width,10,col);tx(146+width,y+9+16*j,fmt(value),9.5,j,teal if j else grey)
note(390,'图中为八步平均绝对误差，横条从零起算。三个设备家族等权。磁系统贡献了合计误差下降的 92.06%。')
title(433,'同一批 72 次采集，逐层增加要求')
for i,(v,t,s) in enumerate([
('25','有效闭环','源端写入，后续沿用同一规则。源端相对旧模型、后续相对两项对照，误差都至少下降 0.05 且降幅至少 10%。磁系统 24 次，谷物系统 1 次。'),
('22','严格复用并恢复隐藏状态','还要胜过强制从头构造、清除记忆及清除后重拟合。源端也通过内部发现和状态还原检验。6 组磁系统设置在 3 次采集中全部通过。'),
('2','再加入上一代全部候选','源端还须胜过第 23 阶段常规候选和人工库存模型，且它们均未达精度线。通过的两次来自不同磁系统设置，均未连续三次通过。')]):
    y=450+77*i
    rect(44,y,53,61,light);tx(84,y+38,v,20,1,teal,1)
    tx(110,y+14,t,11.5,1,ink)
    para(y+35,s,y+58,x=110,w=443,n=10.3,dy=17)
block(690,84,'换一批测试轨迹，结果是否保留？','固定已学模型，改用 4,096 条新测试轨迹，原有两次仍通过，另有一次跨过门槛。此处只改变测试动作，没有重新采集学习数据。主结果仍按原计划记为两次。')
c.showPage()
head(3,'03   /   自主构造','为什么磁矩能学到，库存仍然困难？','学习器没有获得库存、流量或容量公式。研究者提供了保留一个数值到下一步的能力。模型自行搜索如何用当前命令与上一步的数值更新这个数，并拟合它与观测的关系。')
title(183,'先由预测失败触发搜索，再用两条新轨迹检验')
para(210,'六项初始候选包括即时回归、有限时滞回归和线性滤波。至少两条留出轨迹超限才触发搜索。模型用 1 至 3 个节点组合线性变换、整流、绝对值或双曲正切，构造递推更新。',255)
para(273,'模型从 64 对动作中挑一对，前五步不同、后三步相同。若新模型的实测损失下降超过 0.02，且历史差异提供的证据超过 1.645 个仪器噪声单位，就保存新的更新规则。',317)
title(348,'源设备上，哪些条件最难同时满足？')
table(366,[142,72,75,74,75,74],['每类 24 次','旧库失效','写入新图','内部发现','还原状态','强审查'],[[t]+[str(int(val(f,'S',k))) for k in ('bound','write','discover','recover','verified')] for t,f in zip(names,'abc')],3,28)
note(496,'各列分别计数。内部发现要求所有初始候选失效、新模型达标，并胜过原库最佳项和两项清除记忆对照。精度线为中心化读数均方根与 0.1 中较大者的 20%。强审查还要求还原状态并胜过上一代候选。')
title(557,'把模型记住的数，与模拟器真正保存的量比较')
para(584,'评估者在另 128 条轨迹上拟合一次线性映射，再用 512 条新轨迹检验。总体和逐时刻去均值后的决定系数 R² 都要达到 0.80。磁系统的两项均值为 0.947 和 0.948。打乱末步接收的历史值，误差从 0.06715 升到 0.26230。',636)
block(658,115,'两个资源系统，失败原因不同','谷物系统有 20 次旧库失效，但无一次写入的状态能还原剩余谷量。若额外提供真实谷量，达标次数从 7 升至 23。能量系统有两次写入的状态能还原储能量，但当时已有候选达标。两类设备都没有在改变动力学后通过严格复用。')
c.showPage()
head(4,'04   /   同数据对照','对两种神经网络，24 组设置均领先','固定学习器和比较方案后，四种方法使用同一批观测。源设备 S、换传感器 R 和改变动力学 D 各占三分之一权重，跨家族 X 单独报告。每组设置先平均三次独立采集。')
title(183,'八步预测，按设备设置逐一比较')
tabdata=[['CradleWM',fmt(mac('abc','active8')),'—','—','—']]
for k,t in zip(['jepa','comet','sysid'],['向量 JEPA','COMET 式模型','经典系统辨识']):
    d=main['SRD',k]
    tabdata.append([t,fmt(d['ref']),f"{float(d['improvement'])*100:.2f}%",d['wins']+'/24',interval(d)])
table(201,[112,68,80,74,178],['预测方法','八步误差','相对降幅','胜出设置','差值的校正区间'],tabdata,1,29)
note(365,'降幅和胜出次数均指 CradleWM 相对该对照的表现。差值为 CradleWM 减去对照，负值表示误差更小。区间按家族内配对重抽样 30,000 次计算，同时校正八项预定比较。')
title(426,'逐家族看，优势在哪里反转？')
table(445,[139,90,92,88,103],['八步平均误差','CradleWM','JEPA','COMET','系统辨识'],[[t]+[fmt(mac(f,k+'8')) for k in ('active','jepa','comet','sysid')] for t,f in zip(names,'abc')],0,28)
para(585,'相对两种神经网络适配版，三类设备上 CradleWM 的平均误差均更低。对经典系统辨识，能量家族的平均误差高出 0.00389，未满足预定的“每个家族都领先”条件。',636)
block(651,81,'同数据比较的含义','四种方法使用相同的 14 条源轨迹和每个后续任务的 3 条轨迹。两条额外源轨迹由 CradleWM 选取。对照均可保留旧模型、重拟合读数或重新学习。各方法计算量不同。')
note(752,'JEPA 和 COMET 均为五通道向量任务适配版。系统辨识从 44 项模型中选择。数据来自第 24 阶段实验记录、预定比较、汇总、状态诊断及加大测试样本后的复算。')
c.showPage()
c.save()

"""Optional report renderer. Windows, ReportLab and Microsoft YaHei."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pathlib import Path
import re
P=Path(__file__).resolve().parent
for a,f in (("ZH","msyh.ttc"),("Bold","msyhbd.ttc")):
    pm.registerFont(TTFont(a,"C:/Windows/Fonts/"+f))
W,H=600,848
c=Canvas(str(P/"CradleWM-Stage17-Research-ZH.pdf"),pagesize=(W,H))
c.setTitle("CradleWM 第十七阶段 | 可修改的预测模型与知识留存")
ink="#142D3F";body="#243F50";grey="#506A79";teal="#006F67";light="#E4F4EF";line="#D4E1E4";red="#994225";paper="#F1F5F6"
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def tx(x,y,t,n=11,b=False,color=ink,right=False):
    font="Bold" if b else "ZH"
    c.setFillColor(HexColor(color));c.setFont(font,n)
    if right:c.drawRightString(x,H-y,str(t))
    else:c.drawString(x,H-y,str(t))
def para(y,s,n=11.2,w=510,x=45,dy=19,color=body):
    txt=""
    for ch in re.findall(r"[a-zA-Z0-9.+/%−–-]+|.",s):
        if pm.stringWidth(txt+ch,"ZH",n)>w and ch not in "。，、！）’”？":
            tx(x,y,txt,n,color=color)
            y+=dy
            txt=""
        txt+=ch
    tx(x,y,txt,n,color=color)
    return y
def top(no,kicker,title,intro):
    c.bookmarkPage("part"+str(no));c.addOutlineEntry(title,"part"+str(no))
    rect(0,0,600,5,teal)
    tx(44,38,"CradleWM   /   RESEARCH",10,True,teal)
    tx(556,38,"第十七阶段    ·    "+kicker,10,False,grey,True)
    rect(44,51,512,.8,line)
    tx(44,94,title,23,True)
    assert para(123,intro,11.4,505,45,19)<=165
    rect(44,796,512,.8,line)
    tx(44,818,"内部研究报告     /     2026.12.20     /     合成物理系统",9,False,grey)
    tx(556,818,"0%d    /    05"%no,9,True,teal,True)
def title(y,s):
    rect(44,y-11,3,13,teal)
    tx(55,y,s,13.4,True)
def tab(y,head,rows,width,mark=(),h=29):
    assert sum(width)==512
    for i,row in enumerate([head]+rows):
        if i==0:rect(44,y,512,h,ink)
        elif i in mark:rect(44,y,512,h,light)
        elif i%2==0:rect(44,y,512,h,paper)
        x=44
        for j,(txt,w) in enumerate(zip(row,width)):
            b=i in mark or i==0
            fs=10.2 if i else 9.7
            assert pm.stringWidth(txt,"Bold" if b else "ZH",fs)<w-10,(txt,w)
            tx(x+9 if j==0 else x+w-9,y+h*.5+3.5,txt,fs,b,
               "#FFFFFF" if i==0 else (teal if i in mark else body),j>0)
            x+=w
        y+=h
    rect(44,y,512,.7,line)
def box(y,h,name,text):
    rect(44,y,512,h,light);tx(57,y+22,name,11.4,True,teal)
    z=para(y+43,text,10.7,481,57,17)
    assert z<=y+h-7,(name,z,y+h)
def note(y,s):
    assert para(y,s,9.5,509,45,15,grey)<791
def end():c.showPage()

import csv
def data(name):
    with (P/'results'/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def fmt(z):
    return f'{float(z):.4f}'.replace('-','−')
def avg(k,h,part='all',p='adaptive'):
    return fmt(next(x[k] for x in data('means') if x['h']==str(h) and x['part']==str(part) and x['policy']==p))
def contrast(k,h):
    return next(x for x in data('primary') if x['arm']==k and x['h']==str(h) and x['policy']=='adaptive')
def range17(r):
    return '['+fmt(r['lo'])+',   '+fmt(r['hi'])+']'
def cells(y,items):
    for i,(n,s) in enumerate(items):
        x=44+173*i
        rect(x,y,166,70,light if i==0 else paper)
        tx(x+11,y+31,n,20,True,teal if i==0 else ink)
        tx(x+11,y+54,s,10,False,body)
def fit(y,s,limit):assert para(y,s)<=limit
top(1,"主要结果    /    2026.12.20","预测更准了，知识能单独修改了吗？",
    "新版 CWM 用同一种结构预测和修改。在四组全新模拟设备上，32 条序列的短期和长期预测都好于旧版。它能找出多数单项变化，但修好一个部件往往还没有重学整台设备更准。")
cells(170,[("34.6%","相对旧版，8 步误差下降"),("42.9%","相对旧版，32 步误差下降"),("59 / 96","找对部件并改善预测")])
title(276,"相同动作、观测和测试下的终点平均绝对误差")
arms=[('value','CWM 第十七阶段'),('legacy','CWM 第十六阶段'),('sysid','经典系统辨识'),('sysid_cold','经典系统辨识，每次重学'),
      ('cold','新版 CWM，每次重学'),('off','新版 CWM，关闭局部修订'),('plain','新版 CWM，关闭程序生成'),
      ('jepa','JEPA 向量适配版'),('vcd','VCD 向量适配版'),('comet','COMET 向量适配版')]
rows=[[n,avg(k,8),avg(k,32)] for k,n in arms]
tab(292,['方法','8 步误差','32 步误差'],rows,[270,121,121],(1,3),24)
para(578,"每条序列先平均九次遭遇，再平均 32 条序列。误差越低越好。旧版也在本轮新题上运行。三种神经方法使用五维输入并从零训练，结果仅指这三份适配实现。",9.8,505,45,15,grey)
box(626,83,"经典系统辨识仍然领先",
    "新版 8 步误差高 6.78%，32 步高 0.91%。后者的校正区间跨过零，现有证据无法确认长期预测谁更好。关闭局部修订后，新版的 8 步误差反而略低，差距也不确定。")
note(737,"三项优先目标中，统一可修改的预测结构已经实现。新程序在一种设备上显示了收益。全面超越经典系统辨识、稳定修改已有程序以及跨环境重组仍需解决。")
end()
top(2,"统一模型    /    单项修订","同一个预测器里，哪些地方能改？",
    "上一轮预测最准的模型常常没有单独修改状态、读数和规律的接口。现在每一个模型都保留这些部件，连自动生成的计算程序也放在同一个递推过程里。每次修改都检查其他参数有没有一起变动。")
title(177,"一条轨迹怎样从动作变成读数")
tab(193,['部件','在预测中的工作'],[
    ['输入变换','把两路控制动作变成可注入系统的驱动信号'],
    ['初始状态','设定延迟和衰减寄存器的初值，让启动影响随时间变化'],
    ['动力学','结合过去的状态、输入、耦合系数和可选程序推进一步'],
    ['传感器','将内部预测换算成五路仪表读数，可单独调整某一通道']
],[120,392],(),27)
title(364,"单独改变一个部件时，新版能否找对它？")
tab(380,['真实变化','找对并改善','同时胜过重学','新版误差','重学误差'],[
    ['隐藏初态','16 / 32','0 / 32',avg('value',8,2),avg('cold',8,2)],
    ['传感器增益','31 / 32','2 / 32',avg('value',8,3),avg('cold',8,3)],
    ['动力学','12 / 32','0 / 32',avg('value',8,4),avg('cold',8,4)]
],[112,98,111,97,94],(2,),26)
para(507,"要求从实际部署的 A 出发，只改指定部件，探头编号也须正确。严格改善要求误差至少降低 10% 且绝对下降至少 0.05。重学版使用相同的当前数据，放弃历史知识。",10,505,45,16,grey)
box(564,96,"一个实际例子    /    电机 c6",
    "初识时，CWM 给这台电机生成了四个计算表达式。后来第一个探头的增益变了，它保留原先的运算和动力学参数，只改了这个探头。误差从 0.5981 降到 0.4163。重新学习得到 0.7600。")
fit(690,"这项能力依赖可重复的实验。每次遭遇都拿出三条轨迹重复相同动作，以便直接比较新旧读数。初值寄存器的更新方式由研究者提供，找对预测部件也不能保证它等同于真实的物理变量。",776)
end()

top(3,"自主程序    /    有效性与失败","能生成有用的运算，能改好旧程序吗？",
    "CWM 先看基础递推模型留下了哪些规律性的误差，再从过去读数和当前动作中寻找解释。它自己选择输入方向、阈值和运算组合。加法、乘法、平方与平滑门控等基础操作，以及树如何生长，仍由研究者给定。")
cells(176,[("39 / 288","选用了当次生成的程序"),("33 / 288","选中此前未见的结构"),("12 / 288","新结构严格胜过两个对照")])
title(282,"这 12 次都来自电机组")
fit(310,"判定新颖性时去掉数值系数，保留运算与输入位置。每次都与同一段历史下禁止当次生成的版本、以及全程关闭程序生成的版本比较。两者都达到改善门槛才计入。",366)
tab(370,['设备类型','完整模型 8 步','禁用程序 8 步','完整模型 32 步','禁用程序 32 步'],
    [[n,avg('value',8,k),avg('plain',8,k),avg('value',32,k),avg('plain',32,k)]
        for k,n in zip('abcd',['传送带','热交换','电机','声学'])],[88,103,103,109,109],(3,),25)
para(519,"全部设备中，程序生成使 8 步平均误差下降 7.64%。32 步的总体降幅没有通过校正后的区间检验。这个结果提示收益集中在特定机制上。",10.2,506,45,16,grey)
title(584,"已有程序的修改和迁移仍然困难")
fit(612,"35 次局部修改沿用了旧表达式，其中 11 次改对了指定部件。另一方面，替换某个旧表达式的候选出现在 104 次遭遇中，移植整组表达式的候选出现在 49 次遭遇中。两种修改都没有被选中。",675)
box(692,87,"旧候选全部失效的 32 道题，严格解题 0 次",
    "回查所有入围程序和替换方案，哪怕逐题按测试答案挑最好的一个，也没有达到预设误差线。所有对照同样未达线。有限候选的失败不能排除其他方法可能解题。")
end()
top(4,"知识价值    /    记忆与重组","只有五个位置，应该记住哪五台设备？",
    "每次知识库满了，CWM 估计去掉某份知识会让当前验证误差增加多少，再结合过去的贡献和它与其他记录的差异，决定淘汰谁。四种策略都从空库独立运行，每个位置包含模型和三条校准轨迹。")
title(180,"回访时，价值策略找回了 29 个原模型")
memory=[s for s in data('memory') if s['policy']=='adaptive']
pilots=[s for s in data('pilot') if s['policy']=='adaptive']
rows=[]
for arm,n in [('value','价值策略'),('fifo','先进先出'),('lru','最近使用'),('diverse','只看差异')]:
    a,b,d=[r for r in memory if r['arm']==arm]
    values=[float(r['error']) for r in pilots if r['arm']==arm]
    rows.append([n,b['restored']+' / 16',d['restored']+' / 16',fmt(sum(values)/len(values)),fmt(a['error']),avg(arm,8,'late')])
tab(196,['记忆策略','回访 A','回访 B','一条轨迹','完整回访','末三次'],rows,[112,72,72,89,89,78],(1,),26)
para(350,"前两列为完整预算后恢复最初部署模型的次数。后三列为 8 步预测误差。末三次是预设的主要记忆比较窗口，包含困难设备、回访和交叉组合。",10.1,504,45,16,grey)
box(400,91,"少量信息下，留存知识可能更有用",
    "事后仅用首条轨迹做检索，价值策略误差 0.1986，先进先出为 0.8455。允许用完全部数据再学，差距消失。所有方法实际都付出了完整观测预算，本轮没有直接测到节省实验次数。")
title(531,"记住了整机，重新组合仍未产生严格收益")
tab(550,['需要组合的知识','正确方案可选','实际选对','严格胜出'],[
    ['同一 A 的三项修订','8 / 32','0 / 32','0 / 32'],
    ['A 的时间规律和 B 的输入变换','14 / 32','5 / 32','0 / 32']],[219,111,92,90],(),27)
fit(664,"交叉组合保留 A 的时间参数与程序、B 的输入变换，只重新估计连接两者的系数。即使方向正确，仍须同时胜过禁止交叉、整机检索或重学、以及单独重学三个对照。",721)
note(747,"三个记忆对照相对价值策略的末三次差值区间都包含零。五个位置限制模型数量，程序长度不同会造成字节数差异。保存统计特征也不能保证完整保留真实物理机制。")
end()

top(5,"实验约定    /    复核","哪些结论经得住重复检验？",
    "旧题只用于开发。模型与分析方案冻结后，四位上下文隔离的 AI 设计者各自构造八条新序列，不能查看学习代码。每条序列分八个阶段、九次遭遇。题目独立性限于项目内部，没有外部实验室见证。")
title(178,"主动采样主比较，差值为完整模型减去对照")
rows=[]
for name,label in [('legacy','旧 CWM'),('sysid','系统辨识'),('sysid_cold','系统辨识重学'),('off','关闭局部修订'),('plain','关闭程序生成'),('fifo','先进先出'),('lru','最近使用'),('diverse','只看差异')]:
    for h in ([8,32] if name in ['legacy','sysid','sysid_cold','off','plain'] else [8]):
        r=contrast(name,h)
        rows.append([label,str(h),fmt(r['delta']),range17(r),r['wins']+' / '+r['ties']+' / '+r['loss']])
tab(192,['对照','步数','误差差值','校正区间','胜 / 平 / 负'],rows,[132,57,80,142,101],(1,2,9),21)
para(508,"负差值表示完整版更准。最后三行只比较末三次遭遇。按四组设计分别对整条序列配对重采样 20,000 次，对 13 个主比较做 Bonferroni 校正，整体置信水平 95%。推断限于四组设计。",9.8,505,45,15,grey)
title(580,"重复采样和运行核查")
fit(605,"每次遭遇使用 4 次复位读数和 12 条八步轨迹，测试各时长各 128 条。把模型主动选择的三条轨迹换成随机轨迹后，保留三条固定校准轨迹。新版 8 步误差为 0.3164，32 步为 0.5933。单项修订仍有 59 次正确，严格有用的新结构有 17 次。",674)
box(688,92,"复现说明    /    原始记录与恢复方法均已保留",
    "快照写盘时复用了列表，前八条记录各自包含下一次更新。评分时按当时留存的摘要恢复顺序，3,456 份记忆全部吻合。从空库按原种子复跑，两次运行的 1,280 个文件逐字节一致。")
end()
c.save()


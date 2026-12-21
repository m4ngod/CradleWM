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
c=Canvas(str(P/"CradleWM-Stage16-Research-ZH.pdf"),pagesize=(W,H))
c.setTitle("CradleWM 第十六阶段 | 冻结模型后的连续未知世界实验")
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
    tx(556,38,"第十六阶段    ·    "+kicker,10,False,grey,True)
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
def meanrow(subset='all',n=8,policy='adaptive'):
    return next(r for r in data('means') if r['policy']==policy and r['horizon']==str(n) and r['subset']==str(subset))
def fmt(z,d=4):
    return f'{float(z):.{d}f}'.replace('-','−')
def signed(z):
    return f'{float(z):+.4f}'.replace('-','−')
def item(y,head,text):
    title(y,head)
    return para(y+25,text)
def cells(y,items):
    for i,(n,s) in enumerate(items):
        x=44+173*i
        rect(x,y,166,70,light if i==0 else paper)
        tx(x+11,y+31,n,20,True,teal if i==0 else ink)
        tx(x+11,y+54,s,10,False,body)
def para_fit(y,s,limit):
    assert para(y,s)<=limit
def lineplot(y,txt,a,b,limit=1.12):
    tx(45,y,txt,10.6,True)
    for j,(x,color) in enumerate(((a,teal),(b,"#869CAB"))):
        w=315*x/limit
        rect(137,y-13+12*j,w,8,color)
        tx(144+w,y-6+12*j,fmt(x),9.6,True,color if j==0 else body)

top(1,"连续未知世界    /    核心结论","冻结之后，CWM 能独立学到什么？",
    "一套程序连续经历八个阶段。它能找回旧模型，也能用过去的经验改善部分预测。一旦需要把隐藏状态、传感器和物理规律拆开修正，或用新程序解决陌生问题，表现就明显变弱。")
cells(172,[("0.4067","CWM 的 8 步平均误差"),("29 / 32","一条轨迹后找回原模型"),("0 / 32","新程序解开难题")])
title(275,"同一批观测下，经典系统辨识的误差最低")
m={r['arm']:r for r in data('primary') if r['policy']=='adaptive'}
labels=[('sysid','经典系统辨识'),('disabled','关闭局部修订'),('whole_or_cold','整机检索或重学'),('cold','每次从零重学'),('jepa','JEPA 适配版'),('vcd','VCD 适配版'),('comet','COMET 适配版'),('whole','仅检索完整模型')]
rows=[]
for k,s in labels:
    r=m[k]
    rows.append([s,fmt(r['other']),signed(r['delta']),'['+signed(r['lo'])+',  '+signed(r['hi'])+']',r['wins']+' / '+r['losses']])
tab(292,["比较对象","误差","差值","同时校正区间","CWM 胜 / 负"],rows,[137,76,74,139,86],(1,2),27)
para(556,"差值为 CWM 误差减去对照误差，负值表示 CWM 更准。每条序列先平均九次遭遇，再按序列统计胜负。主比较中的八个区间做了多重比较校正。",10,508,45,16,grey)
box(602,83,"局部修订有小幅收益，优于从零学习的证据还不稳",
    "相对关闭局部修订，CWM 平均误差低 2.76%。相对每次重学，平均仅低 2.05%，校正区间包含零。与 JEPA 适配版比较也包含零，且 CWM 在 32 条序列里输了 17 条。")
para_fit(716,"经典系统辨识在四类设备上平均都更准。它每次从 44 个候选中选择，去掉历史检索后误差仍为 0.2723。这说明当前任务中，学好眼前系统本身就很有竞争力。",784)
end()
top(2,"八个阶段    /    逐项检验","预测变准，能否说明找对了原因？",
    "每条序列先认识 A、B 两台设备，再单独或同时改变 A，接着面对陌生设备、旧设备回访和混合设备。模型知道一次新遭遇开始了，只收到控制动作和五路带噪声的读数。")
title(176,"每个阶段的 8 步终点平均绝对误差")
names=['初识 A 和 B','隐藏初态','单个传感器','动力学','三项同时改变','旧候选失效','原样回访','跨设备组合']
rows=[]
for i,name in enumerate(names,1):
    r=meanrow(i)
    rows.append([str(i)+'   '+name,r['n'],*[fmt(r[k]) for k in ['cwm','cold','disabled','jepa','sysid']]])
tab(193,['阶段','次数','CWM','重学','关闭修订','JEPA','系统辨识'],rows,[122,49,67,67,72,66,69],(6,8),26)
para(446,"第一阶段包含两次初识，之后每阶段各一次。各列使用相同测试动作，误差越低越好。此处分阶段比较用于描述结果。",9.8,508,45,15,grey)
title(499,"如果只变一处，模型会只修那一处吗？")
tab(515,['变化来源','找对来源和部件','再胜过原模型','同时胜过重学'],[
    ['隐藏初态','0 / 32','0 / 32','0 / 32'],
    ['传感器','1 / 32','1 / 32','0 / 32'],
    ['动力学','0 / 32','0 / 32','0 / 32']],[131,129,123,129],(2,),25)
para_fit(641,"唯一正确的例子来自流体设备 b3。CWM 只修了第三个探头，备用模型的误差从 0.4629 降到 0.2636。直接重学得到 0.2624。它找对了变化的探头，预测精度却和重学相近。",702)
box(705,75,"第五阶段没有凑齐能重组的三个部件",
    "32 条序列都没有集齐来自同一个 A 的三项正确修订，符合条件的组合从未进入候选集。模型在其中 18 次调用了跨来源特征，这与找回三项指定修改有区别。")
end()

top(3,"结构与表达    /    失效分析","好预测器和可修改的模型分开了",
    "第一次学习 A 时，CWM 有三种常用做法。它可以分开表示状态、规律和读数，也可以学习输入随时间产生的响应，或自动拼出一个计算程序。预测胜出的表示，决定了下一次能对它做哪些修改。")
title(179,"第一次学习 A 后，只有两次能直接修改部署模型的三个部件")
tab(196,["部署的预测器","选用次数","下一次可怎样复用"],[
    ["时间与输入特征","19 / 32","保留或交换特征，重新拟合输出"],
    ["生成的程序","11 / 32","保留完整程序，或再搜索"],
    ["分部件模型","2 / 32","单独改状态、探头或动力学"]],[156,92,264],(3,),28)
para_fit(337,"系统也保留两种可分开修改的备用模型。即使看过测试答案后逐题选其中更准的一个，它们在初识 A 时的平均误差仍有 0.7932，实际部署模型为 0.3467。后续局部修订常常要从一个较差的基础出发。",400)
title(427,"第六阶段，生成了新计算结构，仍未解决旧候选失败的问题")
cells(445,[("32 / 32","旧候选全部超出误差线"),("6 / 32","最终采用未见过的结构"),("0 / 128","回查入围程序后达标数")])
para_fit(543,"每道题都触发了程序搜索，算法根据残差逐步加入运算，并保留四个不同长度的程序。比如在机械设备 a7 上，它将第一路输入连续做三次衰减累积。该程序误差为 0.6827，旧候选中最好的是 0.6279，解题线为 0.3866。",610)
box(626,82,"程序搜索改善了短期预测，长期预测的误差却上升了",
    "比较同一知识库、只关闭本次程序搜索的版本。全部 288 次遭遇中，开启搜索后，8 步平均误差从 0.4180 降至 0.4067，32 步反而从 0.9930 升至 1.0443。")
note(732,"第六阶段的 32 道题全部符合资格。系统辨识平均误差 0.7652，30 次优于 CWM，但包括它在内的全部对照都未过各自题目的同一解题线。回查程序与备用模型使用测试答案，仅供诊断。")
end()
top(4,"知识保留与迁移    /    事后核查","找得回旧机器，能否拼出新机器？",
    "第七阶段重现初识时的 A 或 B。第八阶段把 A 的时间演化与 B 的驱动方式装在一起。两项分别检验完整模型检索和跨设备组合，来源、参数与预测误差都可以沿着日志复核。")
title(178,"回访旧设备，第一条轨迹已经能提供很多信息")
tab(195,["回访时可用的信息","正确来源","原模型完全相同","8 步误差"],[
    ["首条轨迹的 8 次读数","31 / 32","29 / 32","0.3237"],
    ["完整预算后实际部署","24 / 32","22 / 32","0.3164"],
    ["直接指定当初的模型","参照","参照","0.3266"],
    ["本次重新从零学习","—","—","0.3082"]],[193,99,126,94],(1,),27)
para_fit(358,"同一次经历可能保存多个完整模型。找回正确来源比找回当时实际部署的模型容易。拿到全部数据后，CWM 有时会改用新方案。平均误差小幅降低，仍高于直接重学。",415)
title(445,"跨设备组合，32 次中只有 1 次通过严格检验")
tab(463,["逐层核查","符合次数"],[
    ["候选集中同时存在 A 的时间特征和 B 的输入特征组合","32 / 32"],
    ["最终使用两个不同来源的特征","17 / 32"],
    ["两个来源及方向都正确，特征参数逐项一致","2 / 32"],
    ["方向正确，且同时胜过禁止交叉、整机或重学、从零重学","1 / 32"]],[408,104],(4,),25)
para_fit(614,"唯一通过的是机械设备 a1。组合后误差 0.2184，禁止跨来源组合时为 0.3024，直接重学和整机或重学均为 0.3161。经典系统辨识达到 0.1653。",676)
box(687,90,"事后知道正确来源，也只能让两道题通过预测门槛",
    "把 32 次指定方向的候选逐一取出，只有 a1 和 a5 达到双重改善门槛。a5 确实漏选了好方案。更大的困难在于，模型保存的两组统计特征不能稳定地分离时间演化和驱动方式。")
end()

top(5,"实验设计    /    复核边界","怎样读这次冻结实验的证据",
    "模型和评分约定先锁定，四位上下文隔离的 AI 设计者随后分别编写机械、流体、电路和光学模拟器，每类八组参数。设计者看不到学习代码。独立性限于项目内部，尚无外部实验室盲测。")
title(176,"短期和长期表现随设备类型而变")
rows=[]
for code,name in zip('abcd',['机械','流体','电路','光学']):
    r=meanrow(code)
    rows.append([name,*[fmt(r[k]) for k in ['cwm','disabled','jepa','vcd','comet','sysid']]])
for h,policy,name in [(8,'uniform','随机 8 步'),(32,'adaptive','主动 32 步'),(32,'uniform','随机 32 步')]:
    r=meanrow('all',h,policy)
    rows.append([name,*[fmt(r[k]) for k in ['cwm','disabled','jepa','vcd','comet','sysid']]])
tab(193,["条件","CWM","关闭修订","JEPA","VCD","COMET","系统辨识"],rows,[98,69,69,69,69,69,69],(6,),24)
para(404,"前四行为主动采样下各类设备的 8 步误差，后三行为全部设备。随机采样从空库开始，使用同一组世界、噪声和测试动作，严格跨设备组合成功 0 / 32。",9.7,506,45,15,grey)
title(459,"控制了哪些条件")
para_fit(484,"每次遭遇共 100 次五维读数，包括 4 次复位和 12 条八步轨迹。主实验先随机试 6 条，再由 CWM 从 48 条中选出预测分歧最大的 3 条，最后补 3 条随机轨迹。各方法使用相同观测。网络从零训练，参数量、算力和拟合方式各异。",541)
title(573,"怎样判断成功")
para_fit(598,"每次用 128 条未见轨迹测试各时长的五路终点。严格改善须至少降低 10% 且绝对下降 0.05。第六阶段要求旧候选全部超出读数波动尺度的 20%，新结构需回到线内并严格胜过最佳旧候选。新结构指在固定运算语言中组合出未入围过的表达式。",660)
para(684,"主分析在每类设备内按整条序列配对重采样 20,000 次，八项对比用 Bonferroni 校正，整体置信水平 95%。结果只覆盖这四组设计。复跑中 1,280 个记录文件完全一致。",10.2,508,45,16,body)
note(739,"资料包提供预先锁定的方案、模型与世界代码、逐次读数、记忆和对照实现说明。模型清单摘要 6c55d16cf769，世界清单 c54c202b4da9，预测清单 141d3981deb1。本地摘要用于核对内容，不能独立证明时间。")
end()
c.save()


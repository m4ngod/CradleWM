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
c=Canvas(str(P/"CradleWM-Stage18-Research-ZH.pdf"),pagesize=(W,H))
c.setTitle("CradleWM 第十八阶段 | 少量观测、主动停止和知识迁移")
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
    tx(556,38,"第十八阶段    ·    "+kicker,10,False,grey,True)
    rect(44,51,512,.8,line)
    tx(44,94,title,23,True)
    assert para(123,intro,11.4,505,45,19)<=165
    rect(44,796,512,.8,line)
    tx(44,818,"内部研究报告     /     2026.12.20     /     合成物理系统",9,False,grey)
    tx(556,818,"0%d    /    06"%no,9,True,teal,True)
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
def avg(k,h,part='post',p='few'):
    return fmt(next(x[k] for x in data('means') if x['h']==str(h) and x['part']==str(part) and x['policy']==p))
def cells(y,items):
    for i,(n,s) in enumerate(items):
        x=44+173*i
        rect(x,y,166,70,light if i==0 else paper)
        tx(x+11,y+31,n,20,True,teal if i==0 else ink)
        tx(x+11,y+54,s,10,False,body)
def fit(y,s,limit):assert para(y,s)<=limit

def field(policy,part,key):
    return next(x[key] for x in data('mechanisms') if x['part']==part and x['policy']==policy)
def band(x):
    return '['+fmt(x['lo'])+',  '+fmt(x['hi'])+']'
top(1,"主要发现    /    少量观测","只许再试三次，旧知识能帮多少忙？",
    "每条序列先让 CWM 认识两台设备，每台试 12 次。接着连续遇到九种情况，每次只给三条新轨迹。此时局部修订旧知识比从零学习更准。每次给足 12 条时，后者略好，误差为 0.3048 对 0.3087。")
cells(176,[("19.84%","比从零重学的误差低"),("16.17%","比整机检索或重学低"),("18.64%","比经典系统辨识低")])
title(282,"三条新轨迹下，预测误差有多大？")
rows=[]
for label,k in [('CWM 第十八阶段','cwm'),('同一历史库，整机检索或重学','either'),('经典系统辨识，允许历史检索','sysid'),('同一模型，从零重学','cold'),('经典系统辨识，从零拟合','sysid_cold'),('仅检索历史整机','whole')]:
    rows.append([label,avg(k,8),avg(k,32)])
tab(300,['方法','8 步误差','32 步误差'],rows,[264,124,124],(1,),27)
para(513,"每个数字是九次遭遇的五路终点平均绝对误差，再对 32 条序列取平均。误差越小越好。上方百分比与主要检验均以 8 步为准。32 步结果用于描述长期走势。",10.1,504,45,16,grey)
box(567,94,"最强的证据来自局部修订",
    "只改变一个部件的 96 次遭遇中，69 次找对了部件，同时明显胜过沿用原模型和重新学习。把新观测增加到 12 条后，仍能同时胜出的只剩 1 次。两种预算下的历史会各自演化。")
fit(694,"另外三项能力的进展不均衡。自主停止节约了观测，但长期误差的代价仍有不确定性。生成的新运算和跨设备组合还没有表现出稳定收益。",776)
end()

top(2,"局部修订    /    来源核验","变化发生在哪里，旧模型就改哪里",
    "模型拿不到设备标签和变化类型。评分时依次核对它引用的原模型、实际改变的参数、探头编号和新预测。只有相对于指定对照，误差至少下降 10% 且绝对下降至少 0.05，才记为严格胜出。")
title(179,"同一组 96 次单项变化，逐层提高要求")
tab(196,['变化类型','找对部件','胜过原模型','同时胜过重学'],[
    [name, *[field('few',k,m)+' / 32' for m in ('located','strict','beats_cold')]]
    for k,name in [('state','隐藏初始状态'),('sensor','单探头增益'),('law','动力学')]]
    +[['总计','71 / 96','70 / 96','69 / 96']],[140,109,122,141],(4,),27)
box(359,90,"吊车 a0    /    动力学改变",
    "原模型在新设备上的误差是 1.5052。三条轨迹后，从零重学得到 0.7496。CWM 保留初始寄存器、传感器和驱动变换，更新递推规律与输入耦合，误差降到 0.3132。")
title(486,"换一套操作，优势还能留下多少？")
rows=[[name,*[avg(k,8,'post',p) for k in ('cwm','cold','either','sysid')]] for name,p in
    [('重复校准动作','few'),('换用新动作','unpaired')]]
tab(504,['每次三条轨迹','CWM','重学','整机或重学','系统辨识'],rows,[140,85,85,105,97],(2,),27)
fit(616,"换用新动作后，局部修订仍有 67 / 96 次严格胜出。重复相同动作有助于识别同一台设备。原模型的精确恢复次数从 27 / 32 降到了 14 / 32。",679)
note(712,"三条轨迹做交叉验证时，每折只剩两条用于拟合，冻结实现会截去新增的无状态表达式候选。事后把旧版表达式也纳入从零学习，重复动作下的 8 步误差为 0.5837，新动作下为 0.5555。两项仍高于 CWM。此项为补充分析。")
end()

top(3,"自主停止    /    观测成本","遇到熟悉的设备，模型知道何时停手吗？",
    "模型每次先看四个复位读数，随后按需请求八步轨迹。它可以在第 1、2、3、6 条后停止，否则用满 12 条。后续读数由模拟器在收到请求后才产生。动作预先抽取，模型决定试几次。")
title(179,"不同遭遇平均花了几条轨迹？")
names=[('return','原设备回访'),('sensor','传感器变化'),('state','隐藏初态变化'),('law','动力学变化'),('cross','跨设备组合'),('joint','多种变化叠加'),('hard','陌生困难设备'),('decoy','无关设备'),('related','困难设备的近亲')]
for j,(part,name) in enumerate(names):
    n=float(avg('traces',8,part,'auto'))
    y=204+23*j
    tx(46,y+9,name,10.3,color=body)
    rect(164,y,323,10,paper);rect(164,y,323*n/12,10,teal if n<12 else "#557988")
    tx(551,y+9,f"{n:.2f}",10.5,True,ink,True)
para(432,"288 次遭遇中，130 次提前结束。共请求 2,342 条轨迹，比用满预算少 1,114 条。计入每次复位的四个读数后，五维观测由 28,800 次减至 19,888 次。",10.2,504,45,16,grey)
title(503,"平均少用 30.94% 的观测，付出了多少误差？")
tab(519,['安排方式','平均轨迹数','8 步误差','32 步误差'],[
    ['固定六条','6.00',avg('cwm',8,p='six'),avg('cwm',32,p='six')],
    ['同总量均分，事后补算','8.13','0.3334','0.8175'],
    ['CWM 自主停止','8.13',avg('cwm',8,p='auto'),avg('cwm',32,p='auto')],
    ['用满十二条','12.00',avg('cwm',8,p='full'),avg('cwm',32,p='full')]],
    [193,111,104,104],(3,),24)
box(666,103,"预设目标只通过了一部分",
    "目标是至少节约 20% 的观测，两个时长的误差增量上界都低于 0.025。节约量和 8 步预测达标。32 步误差平均增加 0.0170，但校正后上界为 0.0372，仍超出容忍线。计入起始两台设备的学习成本后，总节约量为 25.32%。")
end()

top(4,"表达语言    /    记忆消融","新程序真的在使用它的记忆吗？",
    "基础模型在验证轨迹上的误差过高时，CWM 尝试从剩余误差中提取一个内部变量，学习分支条件、输入方向与更新规则。通过验证的操作可以写入词典。研究者提供一个标量寄存器和判断、保持、写入、更新等指令。")
title(183,"生成一个程序只是第一步")
tab(201,['两台初始设备之后的 288 次遭遇','用满十二条','自主停止','固定六条'],[
  [s,*[field(p,'post',key) for p in ('full','auto','six')]] for s,key in
  [('触发生成搜索','generated'),('新增词典记录','new_entry'),('选用当次生成的操作','chosen_new'),
   ('拓扑未见且含分支与寄存器依赖','new_stateful'),('新操作严格胜过两个对照','useful'),
   ('同时通过寄存器清零检验','confirmed'),('调用此前保存的操作','reuse'),('复用严格胜过两个对照','reuse_win')]],
   [239,99,86,88],(6,8),24)
para(443,"发明的两个对照是本次禁止生成和全程关闭寄存器语言。复用则与本次禁止复用、从零学习比较。清零检验将上一步的寄存器值清掉，其他参数不变，检查误差是否明显上升。",10.1,504,45,16,grey)
title(518,"旧候选全部失效时，32 道难题依然没有解开")
fit(545,"用满预算时，CWM 在 32 题中有 4 次选用新结构。事后逐题用测试答案挑选最佳候选，新操作只在 7 题略胜最佳旧候选，达到严格胜出标准的有 0 题。所有新操作和对照都未达到预设精度。单改选择规则无法解开这些题。",614)
box(636,93,"从困难设备 C 到它的近亲",
    "32 条序列中，有 8 条保留了可调用的 C 操作，只有 1 条实际调用。该例误差为 0.7600，关闭复用时为 0.7356。能保存和执行新操作，与证明新操作有迁移价值之间仍有距离。")
note(755,"新颖性按本序列历史上完整数据候选的运算拓扑、输入位置和分支顺序核对。它不等同于发明新的底层指令，也未检验数学等价性。")
end()

top(5,"知识重组    /    适用范围","知道部件来自哪里，拼起来就能用吗？",
    "本轮把交叉组合的条件收紧。每个知识库位置保留一台完整预测器，以及一份只含两步历史的辅助模型。交叉时保留 A 的时间参数、初值和读出，再接上 B 的完整输入变换与耦合系数，禁止在新设备上重拟合。")
title(185,"三条轨迹的主实验，正确组合没有带来严格胜利")
tab(204,['目标','正确候选可用','实际选对','严格胜出'],[
  ['三项历史修订共同生效','15 / 32','0 / 32','0 / 32'],
  ['A 的时间规律加 B 的驱动','27 / 32','2 / 32','0 / 32']],[210,117,95,90],(),31)
fit(328,"方向并非完全不可辨。27 个可用的正向组合在测试上都比反向组合更准。即使事先知道正确方向，它们也没有一次同时明显胜过禁用组合、整机或重学、单独重学三个对照。",393)
box(413,89,"一次值得保留的例外    /    非重复动作下的光学设备 c5",
    "CWM 按正确方向直接拼接，误差为 0.7046，反向为 1.9098，三个对照都是 1.0333。这是更换校准动作后的 32 次交叉实验中唯一一次严格胜出。")
title(543,"已有知识在哪些情况下会拖累预测？")
tab(560,['三条轨迹，8 步误差','CWM','冷启动','整机或重学'],[
    [label,*[avg(m,8,key) for m in ('cwm','cold','either')]]
    for label,key in [('变化的探头','sensor'),('交叉设备','cross'),('困难设备 C','hard'),('C 的近亲','related')]],
    [193,102,100,117],(1,),26)
fit(722,"难题及其近亲上，调用旧知识的模型平均都输给了从零重学。下一步最值得验证的是，能否在只看少量读数时，判断旧部件在哪些条件下还适用。",778)
end()

top(6,"冻结方案    /    统计复核","主检验、对照与复现范围",
    "模型先冻结，四位上下文隔离的 AI 设计者再分别构造吊车、液压、光学与电力变换系统，各八条参数序列。设计者无法查看模型代码。所有任务都在项目内部生成，尚未经过外部实验室检验。")
title(181,"十二项预设比较，负差值表示左侧误差或成本更低")
names2=['三条与从零重学','三条与整机或重学','三条与系统辨识','三条与从零系统辨识','三条与禁止组合',
'自主停止与十二条','自主停止与六条','自主停止与同预算辨识','自主停止与十二条','自主停止与十二条',
'十二条与关闭语言扩展','十二条与第十七阶段']
tab(199,['左侧与右侧','指标','差值','校正区间','胜 / 平 / 负'],[
 [label,('成本' if z['h']=='paid' else z['h']+' 步'),fmt(z['delta']),band(z),z['wins']+' / '+z['ties']+' / '+z['losses']]
 for label,z in zip(names2,data('primary'))],[151,55,71,138,97],(1,2,10),22)
para(510,"先对每条序列的九次后续遭遇求平均，再在每组内按整条序列配对重采样 20,000 次。采用 Bonferroni 校正，整体置信水平 95%。成本以每次 100 个五维观测为单位。推断限于四组设计。",10,504,45,16,grey)
title(589,"完整预算下，旧版的短期预测更好")
fit(617,"用满 12 条轨迹，新版 8 步误差 0.3087，旧版 0.3021。新版 32 步误差 0.7634，旧版 0.8421，后者属于描述性比较。三条轨迹的优势不能直接推广到所有预算。",683)
box(689,87,"同一组 32 条序列，五种预算策略",
    "每条序列包含两次初始学习和九次后续遭遇。两次完整运行的 800 个文件逐字节一致。额外核查了自主策略全部 352 次遭遇的停止路径。锁文件证明本地内容一致，无法证明外部时间戳。")
end()
c.save()


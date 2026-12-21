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
c=Canvas(str(P/"CradleWM-Stage20-Research-ZH.pdf"),pagesize=(W,H))
c.setAuthor("CradleWM")
c.setSubject("部件兼容性、自动对齐与自主组合")
c.setTitle("CradleWM 第二十阶段 | 何时应该组合旧知识")
ink="#142D3F";body="#243F50";grey="#506A79";teal="#006F67";light="#E4F4EF";line="#D4E1E4";red="#994225";paper="#F1F5F6"
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def tx(x,y,t,n=11,b=False,color=ink,right=False):
    font="Bold" if b else "ZH"
    c.setFillColor(HexColor(color));c.setFont(font,n)
    if not right:assert x+pm.stringWidth(str(t),font,n)<589,(t,x,n)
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
    tx(556,38,"第二十阶段    ·    "+kicker,10,False,grey,True)
    rect(44,51,512,.8,line)
    tx(44,94,title,23,True)
    assert para(123,intro,11.4,505,45,19)<=165
    rect(44,796,512,.8,line)
    tx(44,818,"内部研究报告     /     2026.12.20     /     合成物理系统",9,False,grey)
    tx(556,818,"0%d    /    09"%no,9,True,teal,True)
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
def read(name):
    with (P/'results'/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def n(x):return '%.4f'%float(x)
def sig(x):return ('%+.4f'%float(x)).replace('-','−')
def overview(name,pol='active',scope='all'):
    return next(r for r in read(name+'/means') if r['policy']==pol and r['scope']==scope)
def introbox(y,nums,labels):
    for i,(a,b) in enumerate(zip(nums,labels)):
        x=44+174*i;rect(x,y,164,68,light if i==0 else paper)
        tx(x+11,y+29,a,20,True,teal if i==0 else ink)
        tx(x+11,y+53,b,10,False,body)
def fit(y,s,limit):
    assert para(y,s)<=limit,s

from statistics import mean
from collections import Counter
summary=read('main/summary')
scores=read('main/scores')
def get(what='mixed',q='three',panel='all'):
    return next(t for t in summary if (t['scope'],t['condition'],t['panel'])==(what,q,panel))
def mn(rows,k):return mean(float(r[k]) for r in rows)
def gain(r,k='single8'):return 100*(1-float(r['cwm8'])/float(r[k]))
def pct(v):return '%.2f%%'%v
m=get()
s=get('nonmixed')
assert [int(m[k]) for k in ['used','correct','strict']]==[38,30,2]
assert int(s['used'])==7
def visit(sid,q='three'):
    return next(r for r in scores if r['condition']==q and r['role']=='ab' and r['stream']==sid)
def subtitle(x,y,t):tx(x,y,t,9.6,False,grey)
def barline(y,label,value,cap,maxw=240):
    tx(45,y,label,10.6,color=body)
    rect(248,y-10,maxw,10,paper)
    rect(248,y-10,maxw*value/cap,10,teal)
    tx(551,y,str(value),11,True,ink,True)

top(1,'实验结论    /    三条观测轨迹','两台旧设备的知识，能拼出一台新设备吗？',
    '在 64 次混合设备测试中，CradleWM 自行判断是否组合，以及由谁提供驱动、由谁提供响应。允许组合后，第 8 步末端平均绝对误差下降 6.72%。识别两个真实来源仍然困难。')
introbox(180,[pct(gain(m)),m['correct']+' / 64','7 / 96'],['对同版禁用新配对的降幅','两端来源都正确','非混合任务中采用配对'])
title(287,'同样的观测，哪些方法预测得更准？')
def mainrow(label,key):
    return [label,n(m[key+'8']),n(m[key+'32']),pct(gain(m,key+'8')) if key!='cwm' else '—']
tab(307,['混合设备，误差越低越好','8 步','32 步','8 步降幅'],[
    mainrow('第二十阶段，允许自主组合','cwm'),mainrow('同版，本次禁止跨来源配对','single'),
    mainrow('同版，保留直接拼接与自由重接','rewire'),mainrow('第十九阶段，同一批观测','stage19'),
    mainrow('只在当前设备上重学','cold'),mainrow('独立的经典系统辨识集成','sysid')],[236,85,88,103],(1,2),27)
fit(528,'把新模型与第十九阶段比较，8 步误差降低 32.21%。其中也包含单个旧模块重新使用等改进。要衡量当次跨来源组合的贡献，应看第一、二行。相对自由重接的 1.73% 差异尚不确定。',600)
box(622,102,'整体预测有收益，来源识别还差两次',
    '预设条件要求至少 32 次找对两个来源。本轮 30 次达标，其中 29 次直接选中原始设备，另一次选中了同一设备的回访记录。其余检验达到联合判据的相应要求，完整判据仍未通过。')
note(756,'四类内部合成物理系统，每类八条序列。每个目标获得三条八步轨迹。表中降幅均以对应对照为分母。主结果见第 1–5 页和第 9 页，事后诊断见第 6–8 页。')
end()

top(2,'模型    /    驱动与响应','把驱动方式和机身响应分开学习',
    '想象先见过装有电磁驱动的车架 A，又见过用液压阀驱动的车架 B。新设备把 B 的阀装在 A 上。直接复制阀在 B 上造成的位移，会把 B 自身的惯性和阻尼一起带过去。')
title(184,'一条新轨迹如何产生预测')
for i,(head,bodytext) in enumerate([
    ('①  驱动模块','从来源 B 学习两路命令如何转成两路内部输入。'),
    ('②  接口校准','用新设备的带噪轨迹估计一个 2 × 2 矩阵，调整两路输入的方向和幅度。'),
    ('③  响应模块','用来源 A 的时间响应累加每一步输入的后续影响，输出五路预测。')]):
    y=203+54*i
    rect(44,y,512,47,light if i==1 else paper)
    tx(55,y+27,head,11,True,teal if i==1 else ink)
    assert para(y+20,bodytext,10.5,369,169,16)<=y+39
fit(397,'两端模块由各自的历史观测获得。先拟合带外部输入的自回归，再分解脉冲响应并交替更新两个因子。四参数方案只在目标上估计连接矩阵，并使用复位读数确定基线。',452)
title(481,'学习器在同一批读数上比较三种连接办法')
tab(499,['候选方案','保持不变的部分','目标上估计的部分'],[
    ['直接拼接','A 的递推和 B 的完整输入通路','无'],
    ['自由重接','A 的递推和 B 的动作特征','各滞后、各通道的连接'],
    ['四参数对齐','A 的响应与 B 的驱动因子','两路之间的四个系数']],[105,220,187],(3,),28)
box(643,95,'先验证，再决定是否拼接',
    '拟合连接时按完整轨迹做三折验证。只有配对方案的误差低于最佳非配对方案的 96% 再减 0.002，学习器才接受。每台设备都可以成为后续来源。设备身份、真实部件和正确答案只供评分使用。')
note(757,'两路内部输入、九项动作特征和候选连接形式由研究者指定。模型自主选择来源、方向、连接方案及参数。潜在坐标可旋转，四个系数不能直接解释成真实装配参数。')
end()

top(3,'来源核对    /    兼容性','选对机身，比选对驱动器容易',
    '32 条序列各有两台真正的混合设备。模型在其中 38 次选择配对，24 次采用四参数对齐，14 次采用自由重接，未直接照搬整条输入通路。')
title(178,'64 次混合设备测试，逐层核对')
for i,(label,v) in enumerate([('选择跨来源配对',38),('机身响应的来源正确',38),('驱动和机身来源均正确',30),('分别排除来源后均明显变差',4),('同时明显胜过预设全部对照',2)]):
    barline(211+29*i,label,v,64)
fit(373,'38 次实际配对中，两端都找对的比例为 78.95%。如果把 26 次未配对也计入，正确率为 46.88%。严格正例要求相对和绝对误差同时至少降低 10% 和 0.05。',432)
title(463,'遇到非混合设备，模型能否放弃组合？')
gg=[('旧设备回访','return'),('相同机身，未见过的驱动','partial'),('无关的新设备','novel'),('合计','nonmixed')]
tab(482,['任务','采用配对','允许配对','禁止新配对'],[
    [label,get(k)['used']+' / '+get(k)['count'],n(get(k)['cwm8']),n(get(k)['single8'])] for label,k in gg],
    [206,102,98,106],(4,),27)
box(641,97,'没有亲缘关系的 32 台新设备，全部放弃配对',
    '其余任务发生 7 次额外配对，其中 5 次误差更低，2 次更高。非混合设备平均误差增加 0.0007，校正区间上端为 0.0068，低于预设容许增量 0.025。')
note(757,'排除来源时，去掉当前所有涉及该次遭遇的配对项，重新选型。保留单个来源的用法及等效来源。正确率按模拟器定义的物理来源计算，不能由预测精度直接推断。')
end()

top(4,'场景拆分    /    误差来源','净改善的 82.79% 来自机械组',
    '每组均有 16 次混合设备测试。机械组的 14 次配对都降低了误差，另两次保持原方案。电路组和热交换组在主测中的平均收益较小。')
family=dict(e='机械',f='热交换',g='电路',h='液压')
title(179,'主测按场景拆分，8 步误差')
tab(198,['场景','配对','两端正确','允许配对','禁止配对','降幅'],[
    [label,r['used'],r['correct'],n(r['cwm8']),n(r['single8']),pct(gain(r))]
    for tag,label in family.items() for r in [get(panel=tag)]],[86,55,84,101,101,85],(1,),29)
fit(372,'四组先各自计算相对降幅再取平均，得到 8.30%。主表先平均绝对误差再算降幅，得到 6.72%。只看机械以外的三组，降幅是 1.44%。',423)
title(457,'预测准，是否就说明模型找对了部件？')
fit(483,'机械组有五次，目标使用 D 的驱动器，模型却选了 B。这五次预测都胜过禁用配对的版本。B 和 D 在这里都产生随命令幅度迅速增长的作用力，一个来自阀门，另一个来自螺旋桨。',552)
box(580,107,'错误来源也能带来更低误差',
    '8 次来源判断错误中有 6 次降低了预测误差，合计贡献约 29.56% 的净改善。若只用预测误差评价知识组合，会把某些行为相似、来源不同的驱动器也算成“找对了”。')
note(726,'场景贡献按该组全部任务的误差净减少量占四组合计净减少量计算。主测中 38 次配对共有 26 胜、12 负，另 26 次未配对。上述跨组拆分是描述性分析。')
end()

top(5,'实验回放    /    严格正例','两次成功，分别依赖哪段旧知识？',
    '机械序列 e1 的第 7 次遭遇，模型把第 1 次的驱动装到第 2 次的机身上。液压序列 h5 的第 6 次遭遇则采用第 3 次的驱动和第 2 次的机身。两次都自主选中了四参数对齐。')
title(179,'移除某个来源参与配对的机会，重新选择方案')
tab(199,['第 8 步末端平均绝对误差','机械 e1','液压 h5'],[
    [lab]+[n(visit(sid)[key+'8']) for sid in ('e1','h5')]
    for lab,key in [('实际选用的方案','cwm'),('排除机身来源的配对','drop_r'),('排除驱动来源的配对','drop_d'),
    ('本次不建立新配对','single'),('第十九阶段','stage19'),('独立系统辨识','sysid'),('允许自由重接，去掉四参数方案','rewire')]],
    [280,116,116],(1,),26)
fit(437,'两例都满足事先定义的严格标准。机械例中，自由重接对照也能达到 0.1012，与四参数方案仅差 0.0173。预设严格标准没有要求同时胜过自由重接。',502)
title(530,'更换学习经历，再测相同设备')
tab(549,['三条轨迹复验','机械 e1','液压 h5'],[
    [lab]+[n(visit(sid,'replica')[key+'8']) for sid in ('e1','h5')] for lab,key in [('允许自主组合','cwm'),('本次不建立新配对','single')]],
    [280,116,116],(),26)
box(649,91,'同一份学习记录可以复验，重新学一遍则会改变结果',
    '把测试动作增至 4,096 条，原来两次严格胜例仍成立。更换学习噪声和动作后，两例仍选对两端，但都未再达严格线。复验中唯一严格胜例出现在另一条机械序列 e3。')
note(760,'严格比较含禁用新配对、第十九阶段、重学、整机或重学、独立系统辨识、直接拼接菜单和两种来源排除。')
end()

d=read('probes')
mix=[v for v in d if v['mix']=='1']
cd=[v for v in d if v['role']=='cd']
top(6,'补充实验    /    对齐能力','只改变接口，观察误差如何变化',
    '在相同的 C 型机身和 D 型驱动器之间插入额外的两路混合变换。对同一台设备分别连接和旁路这层变换。保持此前经历、目标动作、测量噪声和测试动作相同。')
title(179,'32 组一一配对的复验，每组另抽 4,096 条测试动作')
tab(200,['8 步误差','旁路变换','加入变换','误差变化'],[
    [lab,n(mn(cd,p)),n(mn(cd,z)),sig(mn(cd,z)-mn(cd,p))]
    for lab,p,z in [('指定来源，直接拼接','plain_raw','true_raw'),('指定来源，四参数对齐','plain_bridge','true_bridge'),
       ('模型自主选择','plain','cwm')]], [211,95,102,104],(2,),29)
fit(347,'指定正确来源后，直接拼接在 31 组里因接口变化而变差。四参数对齐的平均误差仅增加约 0.00006。个别设备仍有波动，加入变换后其中 20 组的误差变大。',412)
title(448,'回到第十九阶段那 32 次失败，校准够不够？')
hist=read('history')
tab(468,['旧设备与旧观测，指定原始来源','8 步误差','32 步误差'],[
    [lab,n(mn(hist,k+'8')),n(mn(hist,k+'32'))] for lab,k in [('直接拼接','raw'),('四参数对齐','bridge'),
    ('使用 B 的特征重接','wire'),('使用通用特征重接','generic_wire'),('仅用目标观测从头学','fresh')]],
    [265,119,128],(5,),24)
box(639,91,'对齐能修复一部分失配，来源的作用仍需单独验证',
    '旧设备上，使用通用动作特征重接比使用 B 的动作特征稍好。新系统主测中，给出正确来源的四参数方案也未能超越机身加通用九维动作特征。')
note(751,'本页为事后分析。旧数据按原测量条数回放，并复用原有的 4,096 条测试动作。新系统只在 CD 任务上改变接口，避免把 AB 和 CD 的机身差异混入这个比较。')
end()

top(7,'补充实验    /    判断错误','34 次没找对来源，原因一样吗？',
    '固定主测的三条轨迹，让研究者给出真正的两份原始来源，再按原有验证误差从三种连接方式中择优。测试使用另一批独立动作。这个诊断可以估计已知来源的价值。')
title(185,'告诉模型真实来源后，哪些任务受益？')
groups=[('原先放弃组合',[r for r in mix if not int(r['cwm_used'])]),
        ('配对但来源错误',[r for r in mix if int(r['cwm_used']) and not int(r['cwm_correct'])]),
        ('已经选对两端',[r for r in mix if int(r['cwm_correct'])])]
tab(205,['主测决定','次数','原预测误差','指定来源误差','改善次数'],[
    [name,str(len(t)),n(mn(t,'cwm')),n(mn(t,'true_cv')),str(sum(float(v['true_cv'])<float(v['cwm'])-1e-9 for v in t))]
    for name,t in groups],[150,62,104,111,85],(1,),29)
fit(352,'26 次放弃组合里，指定来源能改善 16 次。若再允许事后按测试答案挑选连接方式，最多改善 17 次。8 次配错中，改用真实来源只有一次更好。可见不应强制所有设备按物理来源组合。',417)
title(454,'再给一条轨迹，什么动作最有用？')
tab(473,['保留前三条，追加一条','8 步误差','找对来源','额外配对¹'],[
    [lab,n(mn(mix,k)),str(sum(int(r[k+'_correct']) for r in mix))+' / 64',
     str(sum(int(r[k+'_used']) for r in d if r['mix']=='0'))+' / 96']
    for lab,k in [('不追加','cwm'),('随机选动作','random4'),('扩大动作覆盖','cover4'),('按候选分歧与覆盖选动作','active4')]],
    [214,98,99,101],(),26)
box(627,98,'多一次观测提高精度，选择来源仍然困难',
    '三种追加办法都降低了平均误差。当前主动选择没有超过随机或扩大覆盖。下一步值得专门寻找能区分相似驱动器的动作，观察是否能减少错误配对。')
note(746,'¹ 额外配对指在 96 次非混合任务中选择两份来源。追加实验从同一个三轨迹状态分支，换用同一噪声的新动作，结果不写回以后的经历。每次另抽 4,096 条测试动作。')
end()

orders=read('orders')
assert len(orders)==8 and sum(int(t['correct']) for t in orders)==226
top(8,'稳定性    /    观测与顺序','换一批观测，重新排列设备',
    '主测和换种复验采用同一批设备和相同顺序。六条轨迹实验保留前三条观测，再给每台目标设备加三条。各组从空白记忆开始。下表均为 64 次混合任务的 8 步误差。')
title(181,'冻结时设定的两个复验条件')
tab(200,['条件','允许配对','禁止配对','降幅','两端正确','严格成功'],[
    [name,n(t['cwm8']),n(t['single8']),pct(gain(t)),t['correct'],t['strict']]
    for name,q in [('主测，三条','three'),('换种，三条','replica'),('加到六条','six')] for t in [get(q=q)]],
    [110,87,86,71,82,76],(1,),27)
fit(338,'增加到六条后，模型通过单台设备观测已能得到更好的预测。自主配对的次数从 38 降至 20，相对收益缩小。两种复验都没有改变原定主测的结论。',399)
title(430,'事后再换八次顺序、测量噪声和动作')
for i,v in enumerate(orders):
    x=47+64*i
    h=104*float(v['relative'])/.16
    rect(x,468,53,104,paper)
    rect(x,572-h,53,h,teal)
    tx(x+3,563,pct(100*float(v['relative'])),9.1,True,'#FFFFFF')
    tx(x+10,591,'第 %d 轮'%(i+1),9.0,False,grey)
fit(625,'每轮都比禁用配对更准，降幅的算术平均为 11.42%。512 次混合测试中有 321 次实际配对，响应端正确 320 次，驱动端正确 227 次，两端同时正确 226 次。',680)
note(728,'八轮只改变同一批模拟器的遭遇顺序和数据种子。每轮仍先学习四台基础设备，再遇到五台目标。这里的 512 次混合测试共享 32 个系统配置，不能当作 512 个独立世界。')
end()

top(9,'检验与复现    /    冻结方案','十二项预设比较',
    '学习器、对照、评分和判据先冻结，再由四个未查看学习代码的 AI 分别设计模拟器。数据来自内部仿真。按完整序列在四类场景内分层重抽 20,000 次，对十二项比较做 Bonferroni 校正。')
title(180,'误差差值为左侧减右侧，负值代表左侧更好')
labels=['自主组合与禁用配对','自主组合与第十九阶段','自主组合与目标重学','自主组合与系统辨识','自主组合与直接拼接菜单',
    '自主组合与自由重接菜单','自主组合与禁用配对','非混合，组合与禁用配对',
    '指定两端，对齐与直接拼接','指定两端，对齐与通用特征','指定两端，对齐与反向组合','指定两端，对齐与线性特征']
tab(199,['比较','步数','差值','校正区间','胜 / 平 / 负'],[
    [lab,v['h'],sig(v['diff']),'['+sig(v['lo'])+', '+sig(v['hi'])+']',v['win']+' / '+v['tie']+' / '+v['loss']]
    for lab,v in zip(labels,read('main/primary'))],[171,48,70,132,91],(1,6,8,9),22)
note(505,'各序列内先按目标等权平均，再按序列平均。胜平负统计 32 条序列。第 8 行是非混合任务，最后四行由研究者指定原始来源，其余行评价自主选择。在第 5 行，直接拼接菜单与禁用配对给出相同预测误差。')
title(574,'预算和复现范围')
fit(601,'每条序列先遇到四台基础设备，各测 12 条轨迹。随后五台设备各测 3 条，另设 6 条组。每次先读 4 个复位向量，每条轨迹读 8 个五维向量。不同方案共用观测，存储和计算量不同。',667)
box(679,90,'结论适用于固定预算的知识组合',
    '三组共 864 次遭遇，480 次目标测试。每个时长每次使用 512 条独立测试动作。两次完整运行的 288 份原始输出逐字节相同。实验没有重新检验自主停止、视觉学习或七项能力的联合收益。')
end()
c.save()


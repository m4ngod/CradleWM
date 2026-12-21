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
c=Canvas(str(P/"CradleWM-Stage19-Research-ZH.pdf"),pagesize=(W,H))
c.setAuthor("CradleWM")
c.setSubject("统一模型的连续实验、记忆保留与跨设备组合")
c.setTitle("CradleWM 第十九阶段 | 同一个模型能否协调多种能力")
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
    tx(556,38,"第十九阶段    ·    "+kicker,10,False,grey,True)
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

top(1,"统一模型    /    研究结论","同一个 CWM 能协调多少种能力？",
"一套冻结的模型，在没有设备名称和变化标签的情况下，能自行选实验、改公式、调用旧知识并决定停止。严一点问，这几项决定能否相互帮助，稳定地超过更简单的做法？本轮仍未通过这项检验。")
introbox(180,['9 / 32','0 / 32','35.66%'],['一条序列用齐七项行为','同一序列各项收益均达标','相对用满预算节省的观测'])
title(286,'每次都可以做十二条实验，CWM 平均做了 7.54 条')
a=overview('new')
def arm(name,tag='cwm',pol='active'):
    row=overview('new',pol)
    return [name,n(row[tag+'8']),n(row[tag+'32'])]
tab(305,['新世界，误差越低越好','8 步','32 步'],[
    arm('第十九阶段，主动选择并自主停止'),
    arm('固定次数回放，改用随机动作','matched'),
    arm('固定次数回放，只考虑动作覆盖','coverage'),
    arm('相同观测，全程关闭程序生成','static'),
    arm('相同观测，整机检索或重学','either'),
    arm('相同观测，经典系统辨识','sysid'),
    arm('同一规划方法，每次用满十二条',pol='fixed')],[296,108,108],(1,),26)
fit(540,'模型与同次数随机动作相比，8 步误差降低 3.93%。与关闭程序生成相比，误差降低 6.78%。这两项差异在多重校正后仍然成立。与只考虑动作覆盖的对照相比，证据还不充分。',605)
box(628,102,'最容易被误读的数字',
    '9 条序列说明同一个模型确实会使用多种办法。它用过旧操作，并不意味着旧操作帮了忙。新世界中，16 次调用已存操作，没有一次同时明显胜过禁用复用和从零重学。')
note(757,'四类合成系统各八条序列，每条连续遇到 11 次设备。表中为五路末端读数的平均绝对误差，先按遭遇平均，再按序列平均。主检验见第 7 页。第 8–9 页另报事后实验，区分回访、拼接和局部修订的效果。')
end()

top(2,'统一入口    /    同一份记忆','连续十一次遭遇，共用同一份记忆',
    '下表是磁性材料序列 c0 的真实记录。研究者知道左列的变化，学习器只看到两路控制、五路传感器和新的遭遇开始信号。每次选择结束后保存状态，下一次从该状态继续。')
title(181,'一条通过七项行为检查的序列')
names={'A':'初遇 A','B':'初遇 B','sensor':'A 的探头改变','law':'A 的动力学改变','state':'A 的初态改变','joint':'A 的三项同时改变','C':'新装置 C','D':'干扰装置 D','return':'A 再次出现','cross':'两台设备交叉组合','relative':'与 C 同类的新设备'}
labels={'tree':'生成计算表达式','sensor':'重校单个探头','state':'修正初始状态','law':'重拟合动力学','keep':'直接恢复整机','fresh':'从头拟合','reuse':'调用旧操作','graph':'生成状态计算图','invent':'生成条件更新程序'}
trace=[r for r in read('new/scores') if r['stream']=='c0' and r['policy']=='active']
tab(199,['次序','实际变化','模型选定的做法','轨迹数','8 步误差'],[
   [str(i+1),names[r['role']],labels[r['action']],r['n'],n(r['cwm8'])] for i,r in enumerate(trace)],
   [49,153,155,70,85],(3,9,11),24)
fit(514,'第三次，它用四条轨迹校准探头。第九次，只用一条就重新找回 A。第十一次，它从词典取出第一次存下的操作。这个操作来自 A，和新装置共享隐藏过程的 C 并未成为复用来源。',584)
title(605,'七项行为怎样认定')
fit(629,'在同一条未重置的序列中，至少一次选出区别于纯覆盖的动作，主动实验后提前停止，采用新程序，运行读取上一步记忆的指令，定位正确的局部变化，原样找回旧模型，并逐字调用曾保存的操作。',699)
box(706,73,'实现边界','研究者规定基础运算、可用的修改类型和停止规则。模型选择输入、连接、参数和实验动作。整机库有五个位置，操作词典有四个位置。')
end()

top(3,'计算结构    /    记忆消融','一个新程序，真的需要它发明的记忆吗？',
    '在动作和既有模型仍解释不了的误差中，CWM 逐步选择新计算节点。选中一个节点后，后续节点可以读取它上一拍的值。研究者提供更新、保持、限幅等操作，程序自己决定节点间的连接。')
title(179,'从选用到验证，逐层缩小范围')
steps=[('选用本次生成的程序',124),('此前的候选中未见同结构',115),('明显胜过两种关闭生成的对照',28),('再清空新记忆，性能明显变差',2)]
for i,(name,z) in enumerate(steps):
    y=213+i*32
    tx(45,y,name,10.6,color=body)
    rect(249,y-10,246,10,paper);rect(249,y-10,max(2,z/124*246),10,teal)
    tx(550,y,str(z),11,True,ink,True)
fit(353,'分母为 352 次遭遇。28 次严格改善中有 26 次来自表达式，2 次来自新状态计算图。两例都在弹性系统中。新颖性按同一序列中已出现的运算和连线判断，忽略数值常量。',414)
title(441,'弹性系统 a0，第十次遇到与 C 共享内部变化的装置')
fit(467,'模型先试图拼接旧部件，后来改用新图，一度转向复用 C 的操作，最终用满 12 条轨迹选出包含五个记忆变量的图。第 4 个变量读第 3 个的旧值，第 5 个又读取第 4 个的旧值。',525)
def held(s,k):
    return next(z for z in read('holdout') if z['stream']==s and int(z['visit'])==k)
def main(s,k):
    return next(z for z in read('new/scores') if z['policy']=='active' and z['stream']==s and int(z['visit'])==k)
def twice(s,k,rows):
    x=main(s,k);z=held(s,k)
    return [[label,n(x[arm+'8']),n(z[arm])] for label,arm in rows]
tab(538,['保留同一套拟合参数进行干预','主测 128 条','复验 4,096 条'],
    twice('a0',9,[('完整新程序','cwm'),('只切断节点之间的跨步连接','cut'),('每一步清空全部新增记忆','forget')]),[276,110,126],(1,),26)
box(662,89,'这证明了这张图有用，重新学习能否再次发现它仍不确定',
    '换一批测试动作，切断连接仍有损害。但换掉训练时的噪声与动作池后，从空库再学 12 次，只有 2 次切断跨步连接产生同等幅度的损害。')
note(771,'两种关闭生成的对照分别禁止当次生成、全程关闭生成。严格改善要求至少降低 10%，且绝对误差至少降低 0.05。')
end()

top(4,'主动实验    /    同场协作','一次看似成功的协调，经住复验了吗？',
    '磁性材料 c1 第六次遭遇中，初态、探头和动力学一起变化。CWM 先后两次根据读数改变判断，做完第九条实验就停了。以下是当时的三次决定。')
for i,(k,label,s) in enumerate([('3 条','先从头拟合','在 48 个候选动作序列中选出三个。'),('6 条','转向修改旧设备的规律','再选三个，检查这次修改能否解释后续读数。'),('9 条','改用新生成的计算表达式','验证误差和新观测偏差都足够小，提前结束实验。')]):
    y=182+i*55;rect(44,y,512,49,light if i==2 else paper)
    tx(55,y+26,k,12,True,teal);tx(124,y+19,label,10.8,True);tx(124,y+37,s,10,False,body)
title(382,'同样的训练记录，重新抽取独立测试动作')
tab(401,['8 步末端误差','主测 128 条','复验 4,096 条'],twice('c1',5,[
    ('实际部署的模型','cwm'),('同次数，替换为随机动作','matched'),('同次数，只按动作覆盖选择','coverage'),('同数据，去掉选中的表达式类别','minus'),('保留实际动作，从零学习','cold')]),[276,110,126],(1,),26)
fit(587,'主测时，模型比三个指定对照都至少好 0.05。复验中仍然更准，但相比只看覆盖、去掉表达式的两个对照只好约 0.038，低于预设门槛。用同一批读数从零学习也得到了完全相同的最终预测。',653)
box(667,85,'更换学习经历，再次从空库开始','事后对这一案例更换动作池和测量噪声，另跑 12 次。其中 7 次出现了换方案并提前停止的行为，0 次同时明显超过三个对照。')
note(774,'原始 352 次遭遇里，58 次满足同场行为条件。主测 1 次达到三对照收益门槛。全部追加复验中为 0 次。')
end()
top(5,'知识迁移    /    适用条件','改对了部件，预测就一定更准吗？',
    '每类单项变化各有 32 次。评分先检查来源和改动位置，再看 8 步误差能否同时胜过照搬旧模型和从头学习。四类模拟器改变的都是第三路探头，其他通道尚未轮换测试。')
title(182,'统一策略下，收益集中在探头校准')
tab(202,['变化','找对部件','胜过原模型','同时胜过重学'],[
    ['隐藏初态','29 / 32','29 / 32','0 / 32'],['单个探头','30 / 32','30 / 32','5 / 32'],['物理规律','7 / 32','7 / 32','0 / 32'],
    ['合计','66 / 96','66 / 96','5 / 96']],[146,117,117,132],(4,),29)
fit(376,'隐藏初态是最明显的反例。模型往往能找准变化位置，但整体 8 步误差为 0.1976，直接重学为 0.1206。把初态修得比原模型好，仍可能输给对新读数的重新拟合。',433)
title(457,'旧知识跨设备复用的两个断点')
fit(484,'32 次交叉组合中，仅 10 次能从库中取出方向正确的 A、B 两份辅助模型。没有一次实际采用正确拼接。回到旧设备时，21 / 32 次找回了原先部署的完整模型。',539)
fit(558,'困难装置 C 的近亲保留了相同的隐藏更新规则。32 次遭遇中，仅 3 次直接调用了从 C 学来的操作，均未同时胜过关闭复用和从零学习。32 道 C 的旧候选均越过失败线，事后选择最佳新图或函数表也无一达标。',631)
box(648,102,'单独恢复第十八阶段的三条轨迹预算',
    '先给 A 和 B 各 12 条，此后每次三条。局部修订在 20 / 96 次同时胜过两个对照。整体误差为 0.3153，从头学为 0.3195，差异不确定。上一批世界中的 19.84% 优势未在这里重现。')
note(771,'三条轨迹组独立更新记忆。复核修正了来源顺序，三项变化合并正确 4 次，均未达到严格收益门槛。主比较不变。')
end()

top(6,'历史回归    /    接口改编','哪些旧能力带进了同一个模型？',
    '用四组参数，各串联 41 次历史遭遇。每组只初始化一次记忆。下表列出八个阶段的代表任务。旧版与新版使用相同的新观测，旧版自行保留和更新自己的记忆。')
title(181,'历史机制抽查，8 步误差')
oldrows=[]
for label,tag in [('09    单峰共振','s9_resonance'),('12    双输入部件','dial12'),('12    部件装入伺服器','servo12'),('13    滑槽','slot13'),('13    陶器','pottery13'),('14    热膨胀','thermal14'),('15    隐藏初态改变','s15_state'),('16    旧设备回访','s16_return'),('17    电机初识','s17_A'),('18    吊车回访','s18_return')]:
    x=overview('history',scope=tag)
    oldrows.append([label,*[n(x[k]) for k in ('cwm8','prev8','static8')]])
tab(198,['来源和任务','第十九阶段','第十八阶段','关闭生成'],oldrows,[195,106,113,98],(4,5),24)
fit(492,'滑槽的四个变体都选中了新状态图。每步清空新增记忆，平均误差从 0.1094 升到 0.5363。另有一台伺服器直接调用之前从双输入部件学来的操作，误差为 0.4393，关闭复用为 0.6969。',550)
box(573,95,'陶器是一个没有保住的能力',
    '两串操作只在早期是否绘花上不同，出窑前的读数一致。旧专项能记住这段差别。新模型对两种经历的预测几乎相同，四组里没有一组同时答对两种结局。')
title(703,'为什么不能和各阶段的原表直接比')
fit(729,'动作改成两路连续控制，标量读数被复制为五路，部分任务从只读末端改成逐步读数，预算也不同。本页检验同一接口下能否沿用旧能力。所有历史题都参与过开发。',779)
end()

top(7,'统计检验    /    复现','冻结后给出的十二项比较',
    '扭转力学、气体输运与吸附、磁性材料、航行器四类模拟器由未看过学习代码的 AI 分别设计。先冻结学习器和判据，再出题。实验在项目内部完成，未进行外部实验室或真实硬件验证。')
title(178,'差值为左侧减右侧，负值代表误差或成本更低')
rows=[]
for x,label in zip(read('new/primary'),['主动与随机全程','主动与同次数随机','主动与同次数覆盖','主动与关闭程序生成','主动与同数据旧版','主动与整机或重学','主动与系统辨识','主动与用满预算','主动与用满预算','主动与用满预算','三条与重学','三条与整机或重学']):
    rows.append([label,'成本' if x['h']=='cost' else x['h']+' 步',sig(x['delta']),'['+sig(x['lo'])+', '+sig(x['hi'])+']',x['wins']+' / '+x['ties']+' / '+x['loss']])
tab(194,['左侧与右侧','指标','差值','校正区间','胜 / 平 / 负'],rows,[153,57,78,133,91],(2,4,7,10),23)
note(517,'按 32 条完整序列配对，在四类设计内分层重抽 20,000 次。用 Bonferroni 校正 12 项比较，整体置信水平 95%。条件回放只替换当次动作，不写回真实历史。不同方法的计算量未强制相同。')
title(581,'停止时机只通过部分要求')
fit(607,'每次四个复位向量，每条实验再读八个向量。总数从 35,200 降到 22,648，超过节约 20% 的目标。容许误差增量上界为 0.025，8 步的 0.0216 达标，32 步的 0.0311 超线。',661)
box(677,89,'按冻结前的标准，尚不能宣称稳定的自主协调',
    '需在至少两类系统里观察到严格的整条序列收益和同场协调收益，并通过动作与停止两项要求。比较同次数覆盖未通过，长期预测也未通过。所有新世界、逐次记录和检验脚本均随包提供。')
end()

from statistics import mean
def avg(rows,key):
    return mean(float(r[key]) for r in rows)
def total(rows,key):
    return sum(int(r[key]) for r in rows)
def subset(rows,role):
    return [z for z in rows if z['role']==role]
diag=read('diagnostic')
online=read('retention')
ret=subset(online,'return')
assert len(online)==len(diag)==352 and len(ret)==32
assert [total(ret,a+'_restored') for a in ('base','extra')]==[20,32]
assert [total(ret,a+'_n') for a in ('base','extra')]==[116,32]
top(8,'补充实验    /    事后分析','回访旧设备时，模型忘了什么？',
    '主实验的 32 次回访中，目标模型只要还在库里，就能被原样找回。失败的 11 次都是设备 B 的旧模型已被移出。让模型查看此前所有记录，保持识别规则不变，回放中 32 次都能找回。')
title(183,'连续运行再测一次，限制额外记忆容量')
fit(210,'两组都从空库开始，重新抽取测量噪声和动作池，每条序列的回访对象由 A 换成 B 或由 B 换成 A。实验组另存最近移出的五份模型及各自的第一条校准记录。仅当主库没有认出设备时，才用第一条轨迹查询这些旧记录。',270)
def retrow(name,a):
    return [name,str(total(ret,a+'_restored'))+' / 32',str(total(ret,a+'_n')),
            n(avg(ret,a+'8')),n(avg(ret,a+'32'))]
tab(294,['仅统计 32 次回访','原样找回','总轨迹数','8 步误差','32 步误差'],
    [retrow('原有五个位置','base'),retrow('另存五份旧模型','extra')],
    [144,94,87,91,96],(2,),30)
fit(415,'增加的 12 次找回都来自额外记录。每次回访只用一条轨迹。计入复位读数后，回访观测从 1,056 个降至 384 个，减少 63.64%。其余 320 次遭遇中，两组都曾把同一次探头变化错认成旧设备。',480)
title(506,'把后续影响和额外存储一起算进去')
def allrow(name,a):
    return [name,f"{4*len(online)+8*total(online,a+'_n'):,}",'%.1f KiB'%(avg(online,a+'_bytes')/1024),
            n(avg(online,a+'8')),n(avg(online,a+'32'))]
tab(526,['全程 352 次','观测数','平均存储','8 步误差','32 步误差'],
    [allrow('原有五个位置','base'),allrow('另存五份旧模型','extra')],
    [139,86,105,90,92],(),28)
box(638,95,'回访省下的测量，只有一部分转化为全程收益',
    '回访少测 84 条轨迹，其他遭遇多测 12 条。全程观测减少 2.54%，序列化记忆平均增加约 7.1 KiB，两个时长的全程平均误差都略升。增设存档的主要价值是降低再次遇到旧设备时的识别成本。')
note(757,'同一批模拟器的额外试验，每组独立演进，共 704 次遭遇。各时长每次测试 1,024 条动作。按序列化字节计存储，不含运行时临时数组。两组预算上限相同，存储上限不同。')
end()

cross=subset(diag,'cross')
state=[r for r in subset(diag,'state') if r['located']=='1']
assert len(cross)==32 and len(state)==29
assert all(float(r['swap'+h])>float(r['cold'+h]) for r in cross for h in ('8','32'))
top(9,'补充实验    /    事后分析','找回旧模型之后，哪些知识能用？',
    '固定主实验的训练记录和参数，另抽动作来检验两种用法。第一种直接取出两个旧模型拼接，第二种只修正旧模型的初始状态。两项实验都不向后续记忆写入结果。')
title(181,'给出正确来源，直接拼接依然输给从头学习')
fit(208,'目标装置沿用 A 的动力学和 B 的驱动方式。主实验有 22 次已经丢掉 B。本次从历史快照取出两份辅助模型，按指定方向拼接，不在目标上重新拟合。这样能单独检验现有拼接方法。',266)
def drow(t,name,k):
    return [name,n(avg(t,k+'8')),n(avg(t,k+'32'))]
tab(284,['32 次交叉组合','8 步误差','32 步误差'],[
    drow(cross,'主模型实际选用的方案','chosen'),drow(cross,'用相同读数从头学习','cold'),
    drow(cross,'指定来源，直接拼接','swap')],[280,116,116],(1,),26)
fit(417,'两个预测时长上，32 次拼接都比从头学习误差更大。下一步应检验两个部件之间的输入输出如何对齐，以及少量新观测能否校准这种差异。',463)
title(487,'找对初态的 29 次，预测时长改变了优劣顺序')
tab(505,['仅限正确定位的子集','8 步误差','32 步误差'],[
    drow(state,'修正初始状态','chosen'),drow(state,'用相同读数从头学习','cold'),
    drow(state,'保留原模型','unchanged')],[280,116,116],(1,),26)
box(636,100,'限定比较对象，才能看清保留旧规律的收益',
    '与从头学习相比，初态修订在 8 步有 2 次更准，在 32 步有 28 次更准。但在 32 步同时严格胜过重学和原模型的只有 2 次。长期预测的部分优势，保留原模型也能得到。')
note(758,'每次、每个预测时长另抽 4,096 条独立测试动作。上述次数是已有系统上的配对计数。新动作增加了测量精度，独立序列仍为 32 条。第 7 页预设检验保持原样。')
end()
c.save()

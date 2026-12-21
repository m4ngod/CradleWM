"""Build a self-contained Stage 20 viewer from archived decisions."""
import csv,json
from pathlib import Path
p=Path(__file__).resolve().parent
# Materialized run20.curriculum: default_rng([202067,ord(c),g]).permutation(4)
# for c in 'efgh', g in range(8). No runtime NumPy or simulator dependency.
order='adcb badc adbc dcab bcda adcb bacd dbca dacb cdba abdc cbda dacb dacb cadb bcad adbc bdca adbc abcd bdca dcba dbca cadb dcab badc bdca dbca dabc dabc cdab badc'.split()
bank={}
arms='cwm single stage19 sysid cold either direct rewire narrow drop_r drop_d ideal uncalibrated linked reversed receiver driver linear'.split()
with (p/'results/main/scores.csv').open(encoding='utf8',newline='') as f:
    for r in csv.DictReader(f):
        q,s,k=r['condition'],r['stream'],int(r['visit'])
        a=bank.setdefault(q,{}).setdefault(s,[])
        assert k==len(a)+4
        a.append(r)
for q,streams in bank.items():
    assert len(streams)==32
    for s,rows in streams.items():
        assert len(rows)==5
        logs=[json.loads(x) for x in (p/'evidence'/q/s/'log.jsonl').read_text(encoding='utf8').splitlines()]
        tags=list(order['efgh'.index(s[0])*8+int(s[1])])+[r['role'] for r in rows]
        for k,r in enumerate(rows,4):
            d=logs[k];w=d['chosen']
            assert w['name']==r['method'] and ','.join(tags[i] for i in w['src'])==r['origins']
            assert d['visit']==k and d['n']==int(r['n']) and d['inputs']==[z['stored'] for z in logs[:k]]
            menu=sorted(d['menu'],key=lambda t:t['risk'])
            top=next(v for v in menu if len(v['src'])==2)
            solo=d['controls']['single']
            assert (top if top['risk']<.96*solo['risk']-.002 else solo)==w
            assert (w['name']=='bridge')==('matrix' in d)
            vals=[[round(float(r[j+h]),8) if r[j+h] else None for j in arms] for h in ('8','32')]
            rows[k-4]=dict(tag=r['role'],tags=tags[:k],n=d['n'],matrix=d.get('matrix'),
                flags=[int(r[t]) for t in ('mix','used','correct','exact','strict')],
                chosen=w,solo=solo,pair=top,old=d['stage19_action'],values=vals,
                menu=[[z['name'],z['src'],round(z['risk'],8)] for z in menu])
assert len(bank)==3
page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CradleWM · 第 20 阶段实验回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f6f6;color:#153445;font:15px/1.65 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;border-top:5px solid #007769}
main{max-width:1150px;padding:30px 24px;margin:auto}header{color:#006b61;font-weight:bold;letter-spacing:.1em}h1{font-size:clamp(22px,4vw,32px);margin:6px 0}h2{font-size:18px;margin:0 0 12px}p{margin:7px 0}small,footer,.note{color:#506a78;font-size:13px}
section,.buttons,.grid{display:flex;flex-wrap:wrap;gap:10px;margin:15px 0}label{flex:1;min-width:138px;color:#415f6c;font-size:13px}
button,select{font:inherit;border:1px solid #c0d5d5;border-radius:6px;background:white;color:#164253;cursor:pointer;padding:8px 12px}select{display:block;width:100%;margin-top:5px;font-size:15px}button:hover,select:hover{background:#def2ee}button[aria-pressed=true]{background:#006e65;color:white}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b46f18}
article,details{padding:22px;background:white;border:1px solid #d6e4e6;border-radius:10px;min-width:0}article{flex:1 1 410px}.call{background:#e4f5f0;padding:12px 16px;color:#00665b;margin:14px 0;border-radius:5px}.warn{background:#fff2e6;color:#894920}
strong{color:#006e65}hr{border:0;border-top:1px solid #dce8e9;margin:18px 0}.bar{display:grid;grid-template-columns:145px 1fr 65px;gap:8px;font-size:13px;align-items:center;min-height:28px}.track{background:#eff4f5}i{display:block;background:#aec5cd;height:9px}.active i{background:#007668}.active{font-weight:bold;color:#006e65}.bar span:last-child{text-align:right}
table{width:100%;border-collapse:collapse;text-align:left}td,th{padding:6px;border-bottom:1px solid #e2eded}tr:nth-child(even){background:#f2f7f7}td:last-child,th:last-child{text-align:right}.matrix{width:224px;margin:12px auto;background:#f3f8f8;font:16px monospace;border-left:2px solid #03766b;border-right:2px solid #03766b}.matrix td{text-align:center}summary{cursor:pointer;font-weight:bold}.list{max-height:344px;overflow:auto;font-size:13px}footer{margin:18px 0}#jump button{font-size:13px;padding:6px 10px}
@media(max-width:540px){main{padding:18px 12px}article,details{padding:14px}.bar{grid-template-columns:126px 1fr 60px;font-size:12px}.buttons{gap:5px}button{padding:6px}h2{font-size:16px}}
</style><main><header>CRADLEWM　 /　20　·　离线实验回放</header>
<h1>两个旧部件，能否配成一台新设备？</h1>
<p class="note">四类合成系统 · 32 条序列 · 三种观测条件 · 480 次目标决策。回放来自已保存的实验记录，页面不会重新训练。</p>
<div class="buttons" id="jump"></div>
<section><label>观测条件<select id="q"><option value="three">主测 · 三条轨迹</option><option value="six">加测 · 六条轨迹</option><option value="replica">换种子 · 三条轨迹</option></select></label>
<label>场景与序列<select id="s"></select></label><label>目标设备<select id="t"></select></label>
<label>预测时长<select id="h"><option value="0">8 步</option><option value="1">32 步</option></select></label></section>
<div id="overview" class="note"></div>
<div class="grid"><article id="decision"></article><article id="compare"></article></div>
<details><summary id="count"></summary><p class="note">按模型决策时的风险升序排列。双来源候选先列响应，再列驱动。括号内为从 1 开始的遭遇序号。</p><div id="menu" class="list"></div></details>
<footer>前四台设备各测 12 条轨迹，后五台逐次学习。场景名称、真实来源和独立测试误差只用于事后评分。三个条件共享同一批模拟器。严格正例只按 8 步判断，须方向正确，且比禁配对、旧版、重学、检索或重学、独立辨识、直拼菜单、分别移除两来源的八项对照均至少降低 10% 且绝对降低 0.05。</footer></main>
<script>
const db=__DATA__;
const $=id=>document.getElementById(id),q=$('q'),s=$('s'),t=$('t'),h=$('h');
const families={e:'机械振动',f:'热交换',g:'电路',h:'液压'};
const roles={a:'A',b:'B',c:'C',d:'D',ab:'AB 组合',cd:'CD 混合接口',return:'原设备回访',partial:'仅共享 C 响应',novel:'全新设备'};
const methods={bridge:'四参数对齐',wire:'自由重接',raw:'直接拼接',full:'响应配多项式',linear:'响应配线性输入',self:'同源重配',drive_only:'仅复用驱动',generic_wire:'通用驱动重接',stage19:'沿用第十九阶段',legacy_single:'旧版单源',cold:'从头拟合',either:'检索或重学'};
const legacy={fresh:'从头拟合',keep:'原样恢复',reuse:'操作复用',tree:'新表达式',invent:'新指令',law:'修改动力学',sensor:'探头校准',graph:'新计算图',state:'修改初态'};
const labels=['实际预测','同版禁配对','第十九阶段','独立 ARX / FIR','从头学习','检索或重学','仅加入直拼','直拼及自由重接','仅加入四参数配对','移除响应来源','移除驱动来源','四参数对齐','直接拼接','自由重接','反向对齐','仅给响应来源','仅给驱动来源','响应配线性输入'];
const fmt=x=>x.toFixed(4), opt=(v,w)=>'<option value="'+v+'">'+w+'</option>';
s.innerHTML=Object.keys(db.three).sort().map(i=>opt(i,families[i[0]]+' · '+i)).join('');
t.innerHTML=['ab','cd','return','partial','novel'].map(i=>opt(i,roles[i])).join('');
const cases=[['严格正例 · e1','e1','ab'],['严格正例 · h5','h5','ab'],['来源选错 · f3','f3','ab'],['放弃配对 · h0','h0','ab']];
$('jump').innerHTML=cases.map(([a],i)=>'<button onclick="jump('+i+')">'+a+'</button>').join('');
function jump(i){q.value='three';s.value=cases[i][1];t.value=cases[i][2];h.value='0';render()}
function render(){
const seq=db[q.value][s.value],d=seq.find(e=>e.tag===t.value),[mix,used,correct,exact,strict]=d.flags;
const tagname=x=>x==='return'?'回访 '+'ABCD'[Number(s.value[1])%4]:roles[x];
const hist=i=>tagname(d.tags[i])+' ('+(i+1)+')',src=v=>v.length?v.map(hist).join('、'):'无';
const name=w=>methods[w.name]+' · '+src(w.src),th=.96*d.solo.risk-.002;
const ret='ABCD'[Number(s.value[1])%4];
const status=mix?(used?(correct?(exact?'原始来源和方向正确':'等价来源，方向正确'):'来源或方向有误'):'未采用双来源组合'):(used?'非组合目标上采用了双来源':'未采用双来源');
const truth=mix?'响应来自 '+d.tag[0].toUpperCase()+'，驱动来自 '+d.tag[1].toUpperCase()+(d.tag==='cd'?'，中间含未知混合变换':''):d.tag==='return'?'原设备 '+ret+' 再次出现':roles[d.tag];
const items=Object.values(db[q.value]).flat().filter(x=>x.flags[0]);
$('overview').textContent='当前条件的 64 个组合目标中，采用双来源 '+items.filter(x=>x.flags[1]).length+' 次，方向正确 '+items.filter(x=>x.flags[2]).length+' 次，8 步严格正例 '+items.filter(x=>x.flags[4]).length+' 次。';
const matrix=d.matrix?'<hr><h2>实际拟合的四个接口系数</h2><table class="matrix">'+d.matrix.map(row=>'<tr>'+row.map(z=>'<td>'+fmt(z)+'</td>').join('')+'</tr>').join('')+'</table><small>行对应驱动特征，列对应响应通道。系数随坐标基变化。</small>':'';
$('decision').innerHTML='<h2>'+s.value+'　/　第 '+(d.tags.length+1)+' 次遭遇</h2><p>实际任务　'+truth+'</p><p class="note">此前顺序　'+d.tags.map(tagname).join(' → ')+'</p><div class="call '+((mix&&used&&!correct)||(!mix&&used)?'warn':'')+'"><b>'+methods[d.chosen.name]+(d.chosen.name==='stage19'?' · '+legacy[d.old]:'')+'</b>　'+status+(strict?' · 8 步严格正例':'')+'<br>'+(used?'响应　'+hist(d.chosen.src[0])+'<br>驱动　'+hist(d.chosen.src[1]):'历史来源　'+src(d.chosen.src))+'</div><h2>为什么这样选？</h2><p>最佳单源　'+name(d.solo)+'<br>单源风险　'+fmt(d.solo.risk)+'</p><p>最佳配对　'+name(d.pair)+'<br>配对风险　'+fmt(d.pair.risk)+'</p><p class="note">配对风险须低于单源风险 × 0.96 − 0.002，即 '+th.toFixed(6)+'。本次'+(used?'通过门槛，采用配对。':'未通过门槛，选择单源方案。')+'风险来自已测数据，与右侧独立测试误差分开计算。</p>'+matrix;
const v=d.values[+h.value];
function bars(ids){const max=Math.max(...ids.map(i=>v[i]),1e-12);return ids.map(i=>'<div class="bar '+(i===0?'active':'')+'"><span>'+labels[i]+'</span><div class="track"><i style="width:'+100*v[i]/max+'%"></i></div><span>'+fmt(v[i])+'</span></div>').join('')}
const delta=v[1]-v[0];
$('compare').innerHTML='<h2>'+(h.value==='0'?8:32)+' 步末端平均绝对误差</h2><p class="note">每项使用相同的 512 条测试动作，越低越好。每组条形按组内最大值缩放。</p>'+bars([0,1,2,3,4,5,6,7,8,...(used?[9,10]:[])])+'<p class="call '+(delta<0?'warn':'')+'">相对禁配对，误差'+(delta===0?'相同':(delta>0?'降低 ':'增加 ')+fmt(Math.abs(delta)))+'。</p><small>配对菜单均保留单源选项。移除来源时，仅排除使用该次经历的双来源候选。</small>'+(mix?'<hr><h2>事后指定原始来源</h2>'+bars([11,12,13,14,15,16,17])+'<p class="note">使用最初的真实来源另算，反向对齐交换两项来源。此处不参与模型决策。</p>':'');
$('count').textContent='查看全部 '+d.menu.length+' 个候选方案的风险';
$('menu').innerHTML='<table><thead><tr><th>方法</th><th>历史来源</th><th>风险</th></tr></thead><tbody>'+d.menu.map(([m,z,r])=>'<tr><td>'+methods[m]+'</td><td>'+src(z)+'</td><td>'+r.toFixed(6)+'</td></tr>').join('')+'</tbody></table>';
$('menu').scrollTop=0;
Array.from($('jump').children).forEach((btn,i)=>btn.setAttribute('aria-pressed',q.value==='three'&&s.value===cases[i][1]&&t.value===cases[i][2]&&h.value==='0'));
}
[q,s,t,h].forEach(x=>x.onchange=render);jump(0);
</script></html>"""
out=p/'CradleWM-Stage20-Lab.html'
out.write_text(page.replace('__DATA__',json.dumps(bank,separators=(',',':'),allow_nan=False)),encoding='utf8',newline='\n')
print('Built',out.name,out.stat().st_size)

"""Build a self-contained offline viewer from the logged Stage 19 active arm."""
from pathlib import Path
import csv
import json

P = Path(__file__).resolve().parent
def read(name):
    with (P/'results'/name).open(encoding='utf8',newline='') as f:
        return {(r['stream'],int(r['visit'])):r for r in csv.DictReader(f) if r.get('policy','active')=='active'}
scores=read('new/scores.csv')
hold=read('holdout.csv')
assert len(scores)==352 and scores.keys()==hold.keys()
fields='cwm matched coverage minus cold either no_new static no_reuse forget cut'.split()
def values(row,suffix):
    return [round(float(row[f+suffix]),7) for f in fields]
def choice(p):
    return [p['action'],p['src']]
bank={}
for sid in sorted({t[0] for t in scores}):
    logs=(P/'evidence'/'new'/'active'/sid/'log.jsonl').read_text(encoding='utf8').splitlines()
    assert len(logs)==11
    out=[]
    for k,text in enumerate(logs):
        log=json.loads(text)
        s,h=scores[sid,k],hold[sid,k]
        assert all(s[key]==h[key] for key in ['role','action','chain'])
        assert log['decision']['key']==s['key'] and log['n']==int(s['n'])
        assert log['paid']==4+8*log['n']
        if k: assert log['before']==out[-1]['hash']
        events=[]
        for e in log['checks']:
            events.append(dict(n=e['n'],ids=e['ids'],before=choice(e['before']),after=choice(e['after']),
                         surprise=round(e['surprise'],6),diff=any(t['index']!=t['coverage_choice'] for t in e['gain']['steps'])))
        assert sum(len(e['ids']) for e in events)+min(3,log['n'])==log['n']
        out.append(dict(role=s['role'],n=log['n'],reason=s['reason'],final=choice(log['decision']),
                    checks=events,hash=log['after'],base=log['before'][:10],lex=int(s['lex']),
                    regs=int(s['registers']),edges=int(s['edges']),scores=[values(s,'8'),values(h,''),values(s,'32')],
                    chain=int(s['chain']),passed=[int(s['chain_both']),int(h['chain_both'])]))
    bank[sid]=out
assert bank['c1'][5]['passed']==[1,0]
assert bank['a0'][9]['regs']==5 and bank['a0'][9]['edges']==2
assert sum(t['n'] for a in bank.values() for t in a)==2655
assert sum(t['chain'] for a in bank.values() for t in a)==58
assert sum(sum(t['passed']) for a in bank.values() for t in a)==1
html=r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline'">
<title>CradleWM · 第十九阶段实验回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#183441;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:30px 24px}header{border-top:5px solid #00736d;background:#122e3f;color:white}header main{padding-block:22px 26px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,4vw,34px);margin:6px 0}header p{color:#d9e4e9}header b{color:#8be2d0;letter-spacing:.1em;font-size:13px}b{font-weight:650}
button,select{font:inherit;border:1px solid #bfcecf;color:inherit;border-radius:7px;padding:7px 12px;background:white;cursor:pointer}button:hover,select:hover{border-color:#00736d}button:focus-visible,select:focus-visible{outline:3px solid #dd922b}
.controls,.row{display:flex;gap:9px;flex-wrap:wrap;align-items:center}.controls span{margin-left:auto}select{font-weight:650}
nav{display:grid;grid-template-columns:repeat(11,1fr);gap:4px;margin:18px 0 9px}nav button{padding:8px 0;text-align:center;white-space:nowrap;font-size:14px}small{font-size:12px}nav small{display:block;opacity:.85}
button[aria-pressed=true]{background:#006d64;color:white;border-color:#006d64}
.grid{display:grid;grid-template-columns:1fr 1.09fr;gap:16px;margin:20px 0}
article{background:white;border:1px solid #dce4e2;border-radius:12px;padding:22px;min-width:0}h2{font-size:19px}h3{font-size:16px}h2+p,.note{font-size:13px;color:#4c6671}
.block{border-left:2px solid #98cfc5;margin:14px 0 0 6px;padding-left:15px;position:relative}.block:before{content:"";background:#008479;position:absolute;top:7px;left:-6px;width:10px;height:10px;border-radius:50%}
.insight{padding:16px 18px;background:#e0f2ed;border-radius:9px;margin:15px 0;color:#095850}.insight b{display:block;margin-bottom:3px}
.ticks{display:flex;gap:4px;margin:12px 0}.ticks i{height:8px;background:#e4eaea;flex:1;border-radius:2px}.ticks .paid{background:#09796d}
.row{margin:15px 0;gap:5px}.row button{font-size:13px;padding:6px 9px}
.bar{display:grid;grid-template-columns:130px 1fr 68px;gap:10px;align-items:center;padding:4px 0;font-size:14px}.bar i{display:block;height:10px;background:#b3c8ce;border-radius:2px}.bar strong{text-align:right;font-weight:500}.best{color:#006d64;font-weight:700}.best i{background:#008479}.best strong{font-weight:700}
details{border-top:1px solid #d8e3e1;padding-top:12px;margin-top:16px}summary{cursor:pointer;font-weight:600}details p{margin-top:8px}
#caption{color:#355462;font-size:14px}code{font-size:12px}#explain{background:#fff4df;color:#714329;margin-bottom:18px}
@media(max-width:920px){nav{grid-template-columns:repeat(6,1fr)}.controls span{margin-left:0}.grid{grid-template-columns:1fr}.controls{font-size:14px}}
@media(max-width:560px){main{padding:20px 12px}article{padding:16px 13px}nav{grid-template-columns:repeat(4,1fr)}.controls span{width:100%}.bar{grid-template-columns:120px 1fr 56px;gap:6px;font-size:13px}.row button{font-size:12px;padding:5px}.controls button{padding:7px}.controls select{max-width:72%}}
</style>
<header><main><b>CRADLEWM　/　19　　离线实验回放</b>
<h1>同一个模型怎样应对连续变化？</h1>
<p>32 条模拟序列，每条从空库开始，连续遇到 11 台次设备。选择一条序列，看它测了几次、改了什么，以及这次决定有没有用。</p></main></header>
<main>
<div class="controls"><label for="seq">序列</label><select id="seq"></select><span>重点案例</span><button id="first">磁性材料 · 复验失效</button><button id="second">弹性连杆 · 五个记忆量</button></div>
<nav id="nav" aria-label="选择遭遇"></nav>
<div class="note" id="caption"></div>
<div class="grid">
<article><div id="decisions" aria-live="polite"></div></article>
<article><h2>同一台设备的预测误差</h2><p>五路末端读数的平均绝对误差，越低越好。每个视图单独缩放。</p>
<div class="row" id="test"><button>8 步主测</button><button>8 步追加复验</button><button>32 步主测</button></div>
<div id="bars" aria-live="polite"></div><div id="summary"></div>
<details><summary>这些对照如何解读？</summary>
<p>同数随机和同数覆盖使用相同的先前记忆、实验条数和噪声位置，分别改用随机动作和只考虑动作覆盖的选择方法。它们单独回放这一次遭遇，不改变后续历史。</p>
<p>其余对照沿用模型实际看到的观测。“禁用选中类别”只在当前菜单去掉整类获选方案。从零重学不读历史，整机或重学允许整机检索。全程关闭语言扩展的对照独立维护历史。</p>
<p>清空新记忆只把附加程序上一步的记忆量置零。断开节点连接保留节点自己的记忆。没有相应结构时，这两个操作不会改变数值。</p></details>
</article></div>
<div class="insight" id="explain"></div>
<h3>读数与判定口径</h3>
<p class="note">控制器只接收已取得的观测、预算和动作候选。设备名称、变化类别、未测读数与测试答案均不可见。每次先记 4 个复位读数，每条轨迹另记 8 个五维读数。主测使用 128 条独立动作序列，追加复验用同一组已学模型重测另外 4,096 条，未重新训练。这里切换的是已完成的实验记录。</p>
<p class="note">同场协调要求已有历史，主动选择偏离单纯覆盖，测量后改变方案类别或来源，最终采用修订、生成、重组或复用并提前停下。严格通过还要求 8 步误差同时比同数随机、同数覆盖和禁用选中类别低至少 10% 且低至少 0.05。352 次遭遇中有 58 次出现这条决策链，主测 1 次严格通过，追加复验 0 次。</p>
</main>
<script>
const bank=__DATA__;
const $=id=>document.getElementById(id);
const family={a:'扭转与弹性',b:'气体输运',c:'磁性材料',d:'浮体运动'};
const roles={A:'原机 A',B:'原机 B',state:'初态变动',sensor:'探头变动',law:'规律变动',joint:'三项变化',C:'难题 C',D:'干扰 D',relative:'C 的近亲',return:'旧机回访',cross:'跨机组合'};
const names={fresh:'基础模型重学',keep:'保留旧模型',law:'修改动力学',sensor:'校准传感器',state:'修改初始状态',reuse:'复用旧操作',tree:'生成新公式',invent:'生成记忆指令',graph:'生成计算图',table:'学习函数表',swap:'替换驱动',join:'合并历史修改'};
const reason={predictable:'验证误差和新增观测误差已达停止条件',repeat:'校准读数与已有记录吻合',confirmed:'新实验支持了原来的局部修改',cap:'已用满本次预算'};
const labels=['统一模型','同数随机','同数覆盖','禁用选中类别','从零重学','整机或重学','禁用本次生成','全程关闭语言扩展','禁用本次复用','清空新记忆','断开节点连接'];
const desc=([act,parents])=>names[act]+(parents.length?'（源自第 '+parents.map(i=>i+1).join('、')+' 次）':'');
let sid='c1',index=5,metric=0;
$('seq').innerHTML=Object.keys(bank).map(k=>'<option value="'+k+'">'+k+'　'+family[k[0]]+'</option>').join('');
function go(id,k,m=metric){
 sid=id;index=k;metric=m;$('seq').value=sid;
 const series=bank[sid],d=series[k],v=d.scores[m],max=Math.max(...v), special=sid==='c1'&&k===5,graph=sid==='a0'&&k===9;
 $('nav').innerHTML=series.map((t,i)=>'<button data-k="'+i+'" aria-pressed="'+(k===i)+'"><small>'+String(i+1).padStart(2,'0')+' · '+t.n+' 条</small>'+roles[t.role]+'</button>').join('');
 $('caption').textContent='本序列共测 '+series.reduce((s,t)=>s+t.n,0)+' 条轨迹。上方名称来自评分记录，模型作决定时看不到这些标签。';
 let initial=d.checks.length?d.checks[0].before:d.final;
 const blocks=d.checks.map(e=>'<div class="block"><b>测完 '+(e.n+e.ids.length)+' 条　'+desc(e.after)+'</b><div class="note">新测 '+e.ids.length+' 条，候选编号 '+e.ids.join('、')+'。'+(e.diff?'选择与单纯覆盖有差异。':'选择与单纯覆盖一致。')+'旧方案在新增读数上的误差为 '+e.surprise.toFixed(4)+'。</div></div>').join('');
 $('decisions').innerHTML='<h2>'+sid+'　/　第 '+(k+1)+' 次　'+roles[d.role]+'</h2><p>已测 '+d.n+' / 12 条轨迹，共 '+(4+8*d.n)+' 个五维读数。</p><div class="ticks">'+Array.from({length:12},(_,i)=>'<i class="'+(i<d.n?'paid':'')+'"></i>').join('')+'</div><div class="block"><b>校准 '+Math.min(3,d.n)+' 条　'+desc(initial)+'</b></div>'+blocks+'<div class="insight"><b>最终采用　'+desc(d.final)+'</b>'+reason[d.reason]+'。'+(d.regs?'计算图含 '+d.regs+' 个自带记忆的节点，跨节点连接 '+d.edges+' 条。':'')+'</div><p class="note">操作库已存 '+d.lex+' / 4 项。每批候选动作编号均为 0 至 47。新增观测误差综合轨迹全程与末端，不直接等于右侧测试误差。</p><details><summary>核对连续记忆</summary><p class="note">本次学习前的知识库摘要与上次学习后的摘要相接。第一台设备从空库开始。此处展示摘要的前十位。</p><code>'+d.base+' → '+d.hash.slice(0,10)+'</code></details>';
 Array.from($('test').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===m));
 $('bars').innerHTML=v.map((n,i)=>(i===3&&d.final[0]==='fresh')?'':'<div class="bar '+(i===0?'best':'')+'"><span>'+labels[i]+'</span><i style="width:'+(100*n/max)+'%"></i><strong>'+n.toFixed(4)+'</strong></div>').join('');
 const txt=m===2?'32 步为长期预测，单次协调检验只用 8 步。':!d.chain?'本次未形成预设的完整协调链。':d.passed[m]?'本次达到三项严格改善门槛。':'本次形成了协调链，未同时达到三项改善门槛。';
 $('summary').innerHTML='<div class="insight"><b>'+(m===1?'追加复验 · 4,096 条':'主测 · 128 条')+'</b>'+txt+'</div>';
 $('explain').textContent=special?'这次先重学，再尝试修改旧规律，最后选了新公式。主测三项对照均过线。换 4,096 条测试动作后，模型仍领先，但相对同数覆盖和禁用选中类别的绝对优势都缩小到约 0.038，未达 0.05。':graph?'这次用满了 12 条轨迹。切换至追加复验，查看清空记忆或切断节点连接后的误差。新计算图对这次预测有帮助，尚不能据此断定能稳定再次学出同样的结构。':'本序列的 11 次遭遇共用一份有限知识库。记录中采用某项能力，并不能单独证明它带来收益。请对照相同实验次数和相同输入条件下的误差。';
}
$('seq').onchange=e=>go(e.target.value,index);
$('nav').onclick=e=>{const b=e.target.closest('button');if(b)go(sid,Number(b.dataset.k))};
Array.from($('test').children).forEach((b,i)=>b.onclick=()=>go(sid,index,i));
$('first').onclick=()=>go('c1',5,0);$('second').onclick=()=>go('a0',9,1);
go(sid,index);
</script></html>"""
raw=json.dumps(bank,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
assert json.loads(raw)==bank
target=P/'CradleWM-Stage19-Lab.html'
target.write_text(html.replace('__DATA__',raw),encoding='utf8',newline='\n')
print('PASS',len(bank),len(scores),target.stat().st_size)

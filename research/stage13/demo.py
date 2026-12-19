"""Make a self-contained, offline viewer for the two fitted programs and the simulator.
Run from stage13. No model training or network access required.
"""
from pathlib import Path
import json
from stress.extra import make,names
from discover import Program
D=Path(__file__).resolve().parent
records=json.loads((D/'results/extra_programs.json').read_text())
def example(group,kind):
    case={row['method']:row['program'] for row in records if row['family']==4 and row['group']==group}
    go,out=make(group,1)
    buttons=names(group,1)
    ids=[buttons.index(n) for n in ('成型','绘花','素烧','施釉','出窑')]
    assert group==0
    assert Program(**case['adaptive']).run(ids)[1]==1
    assert Program(**case['fixed10']).run(ids)[1]==2
    return dict(names=buttons,go=go,out=out,route=ids,adaptive=case['adaptive'],fixed=case['fixed10'])
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CradleWM 实验室 · 它还记得绘花吗？</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0;color:#173844;background:#f7f5ed}
main{width:min(860px,94%);margin:auto;padding:30px 0}
header,footer{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;font:600 13px/1.45 system-ui;color:#47636b}
header{border-bottom:2px solid #0d6a63;padding-bottom:12px}header strong{letter-spacing:1.5px;color:#09625b}
h1{font-size:clamp(26px,5vw,38px);line-height:1.3;letter-spacing:-.03em;margin:22px 0 8px}
h2{font-size:19px;margin:22px 0 8px}p{margin:6px 0 14px}button,label{font:inherit;cursor:pointer;min-height:44px}
button{background:#fff;border:1px solid #9bb3ae;color:inherit;padding:7px 14px;border-radius:7px}button:hover{border-color:#005d57}
button:focus-visible,input:focus-visible{outline:3px solid #cb722d}
button[aria-pressed=true],.major{background:#095e59;color:#fff;border-color:#095e59}
.inline{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
label{display:inline-flex;align-items:center;gap:8px}input{height:19px;width:19px;accent-color:#095e59}
.lab{background:#fff;border-radius:14px;padding:clamp(12px,4vw,26px);box-shadow:0 1px 4px #0b3b3617}
.tray{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin:14px 0}.tray button{padding:9px 2px;font-size:clamp(13px,3vw,16px)}
.tray small{display:block;opacity:.82}.numbers{font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;margin-bottom:12px}
td,th{padding:8px 4px;text-align:center;border-bottom:1px solid #d7e5e2}th{font-weight:500;color:#475b68;font-size:14px}th:first-child,td:first-child{text-align:left}
td{font-weight:600}.ok{color:#00665d}.wrong{color:#98360b}.summary{border-left:4px solid #0b7267;background:#e7f4ef;padding:12px 14px;margin:14px 0 8px}
.subtle,.explain,footer{font-size:14px;color:#45616c}
.explain{margin-top:6px}.box{display:inline-block;padding:2px 8px;border-radius:3px;background:#f1f4f6;color:#174560;font-weight:600;margin:2px}
.diff{background:#fce0b9;color:#873d09}details{margin-top:20px}summary{cursor:pointer;font-weight:600}footer{border-top:1px solid #a6beba;margin-top:26px;padding:16px 0}
@media(max-width:520px){body{font-size:15px}td,th{padding:8px 2px;font-size:13px}.lab{padding:12px}.box{margin:1px;padding:2px 6px}}
</style>
<main>
<header><strong>CRADLEWM　/　13</strong><span>陶艺工坊　·　第 1 组　·　内部仿真</span></header>
<h1>出窑时，它还记得绘过花吗？</h1>
<p>两件陶器经历相同的制作流程，只有甲在湿坯上绘了花。绘花时机器读数是 0。素烧、施釉时，两件陶器的读数也一样。只有出窑才会揭晓这一步的影响。</p>
<div class="lab">
<div class="inline"><button id="start">从头看</button><button id="next" class="major">下一步</button><label><input type="checkbox" id="erase">让 CWM 忘记甲的绘花动作</label></div>
<nav class="tray" aria-label="选择制作步骤" id="tray"></nav>
<div aria-live="polite" class="numbers">
<table><thead><tr><th>本步读数</th><th>甲 · 绘花</th><th>乙 · 素面</th><th>预测</th></tr></thead><tbody id="body"></tbody></table>
<div class="summary" id="explain"></div>
<div id="memory"></div>
</div>
<div class="explain">数字代表程序在这一步之后留下的记忆。橙色标出两件陶器之间的不同。出窑后设备会回到初始状态。</div>
</div>
<h2>你可以这样试</h2>
<p>先点“施釉”，观察两件陶器的记忆。再点“出窑”，勾上“忘记”，看看 CWM 会把甲的得分改成多少。擦除只影响预测，不改变陶器。</p>
<details><summary>实验是怎样做的？</summary>
<p>这台模拟设备有五个按钮。本组订单想要一层釉的素面陶器，乙满足两项，得 2 分。甲只满足一项，得 1 分。乙跳过绘花，因此该步没有读数。</p>
<p>固定试法会在每段经历之后，分别试一次每个键，或把同一个键连按两次。CWM 会寻找新的按键组合，发现哪些经历会在以后造成结果差异。两者最多可以测量 768 次。固定试法在本组完成既定测试后提前结束。</p>
<p>此页直接运行保存下来的两个程序和装置模拟器。“忘记”会在甲绘花完成后，恢复它绘花前的内部记录，后续计算照常。每个记忆格代表“假如现在试一连串操作，最后会看到什么”。读数为 0 仍可能有意义。</p>
</details>
<footer><span>本地运行 · 无需联网</span><span>CradleWM　/　2026.12.20</span></footer>
</main>
<script>
const D=__DATA__;
const calc=(tree,x)=>{let n=tree;while(n[0]==='if')n=n[x[n[1]]===n[2]?3:4];return n[0]==='get'?x[n[1]]:n[1]};
function execute(side,until,forget) {
 let state=0,truth=null,objects=[D.adaptive,D.fixed], registers=objects.map(p=>p.start), y=[null,null];
 for(let j=0;j<=until;j++){
    const a=D.route[j];
    if(j===1 && side===1){truth=null;y=[null,null];continue}
    truth=D.out[state][a];state=D.go[state][a];
    for(let i=0;i<2;i++){
      const x=[a,...registers[i]],p=objects[i];y[i]=calc(p.readout,x);
      if(!(forget&&j===1&&side===0&&i===0)) registers[i]=p.updates.map(t=>calc(t,x));
    }
 }
 return {truth,y,registers};
}
const by=id=>document.getElementById(id),names=['成型','绘花','素烧','施釉','出窑'];
let step=4;
function show(){
 const f=by('erase').checked,a=execute(0,step,f),b=execute(1,step,f);
 Array.from(by('tray').children).forEach((item,i)=>item.setAttribute('aria-pressed',String(i===step)));
 const cell=z=>z===null?'跳过':z;
 const row=(label,x,y,ref)=>'<tr><td>'+label+'</td><td>'+cell(x)+'</td><td>'+cell(y)+'</td><td>'+(ref?'实测':x===a.truth&&y===b.truth?'<span class="ok">符合</span>':'<span class="wrong">有误</span>')+'</td></tr>';
 by('body').innerHTML=row('装置',a.truth,b.truth,true)+row('CWM',a.y[0],b.y[0],false)+row('固定试法',a.y[1],b.y[1],false);
 const different=a.registers[0].some((v,i)=>v!==b.registers[0][i]);
 by('explain').textContent=step===0?'成型后两件陶器完全相同。':step===4?(f?'一旦抹掉绘花形成的记忆，CWM 就把甲也预测成了 2 分。':'CWM 正确区分了两件陶器。固定试法给两件都打了 2 分。'):different?'尽管这一步看不到成品得分，CWM 内部已经给两件陶器留下了不同的记录。':'绘花造成的差别已经从 CWM 的记忆中消失。';
 const rowM=(who,r,s)=>who+r.map((v,i)=>'<span class="box '+(v!==s[i]?'diff':'')+'">'+v+'</span>').join('');
 by('memory').innerHTML='<div class="explain">CWM 完成本步后的记忆</div>'+rowM('甲　',a.registers[0],b.registers[0])+'<br>'+rowM('乙　',b.registers[0],a.registers[0]);
 by('next').textContent=step===4?'重新演示':'下一步';
}
names.forEach((n,i)=>{const b=document.createElement('button');b.innerHTML='<small>0'+(i+1)+'</small>'+n;b.onclick=()=>{step=i;show()};by('tray').appendChild(b)});
by('next').onclick=()=>{step=(step+1)%5;show()};
by('start').onclick=()=>{step=0;by('erase').checked=false;show()};by('erase').onchange=show;show();
</script></html>"""
if __name__=='__main__':
    (D/'CradleWM-Stage13-Lab.html').write_text(html.replace('__DATA__',json.dumps(example(0,1),ensure_ascii=False)),encoding='utf8')


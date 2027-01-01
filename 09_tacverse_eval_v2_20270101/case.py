"""用实际末帧和历史互换的复算坐标生成离线交互对照，图像像素保持原样。"""
from pathlib import Path
import json
import base64
import sys

out=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else out.parent/'tacverse_eval_review'
raw=json.loads((out/'dense.json').read_text())['dense']
j=raw['point71']
payload=dict(images={k:base64.b64encode((folder/(k+'_last.png')).read_bytes()).decode()
                     for k in ('ref','base','cnn')},
             outcomes=raw['history_swap'],ref=[j['ref_x'],j['ref_y']])
s="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>卷尺 03 · 为什么同一张图会得到两种误差</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#152d36;font:16px/1.7 system-ui,sans-serif}
main{max-width:930px;margin:28px auto;padding:0 22px}h1{font-size:clamp(24px,4vw,32px);margin:4px 0 12px;line-height:1.3}
strong,small{color:#00665e}small{font-size:14px;font-weight:700}
p{margin:.6em 0}.group{margin:18px 0 8px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button{font:inherit;background:white;color:inherit;border:1px solid #afc8c7;border-radius:8px;cursor:pointer;padding:6px 14px}
button[aria-pressed=true]{background:#005a56;color:white;border-color:#005a56}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:16px;margin:16px auto 8px}
section{background:white;padding:14px 18px;border-radius:12px;box-shadow:0 1px 4px #15313612}
svg{display:block;width:100%;margin-top:10px;border-radius:8px;background:#e5ebea}
output{font-size:24px;font-weight:bold;color:#005a56}#answer{border-left:5px solid #00796f;margin:15px 0}
.muted{color:#4e666f;font-size:14px}
@media(max-width:620px){main{padding:0 12px}.grid{gap:7px}.grid section{padding:8px;font-size:13px}.group b{width:100%}}
</style>
<main>
<small>卷尺 03　/　编号 71　/　第 1407 帧</small>
<h1>同一张 CNN 图，为什么会差 16 像素？</h1>
<p>先保持末帧不变，只切换跟踪器记住的上一帧位置。右图里的黑点没有移动，跟踪器选中的点却会改变。</p>
<div class="group"><b>① 跟踪历史</b><button id="hcnn">CNN 路径</button><button id="hbase">原模型路径</button></div>
<div class="group"><b>② 末帧图像</b><button id="icnn">CNN 重建</button><button id="ibase">原模型重建</button><label><input type="checkbox" checked id="show">显示标记</label></div>
<div class="grid">
<section>真实帧 · 自动参考点<svg id="ref" viewBox="63 191 58 48"></svg></section>
<section><span id="tag"></span> · 跟踪器选中的点<svg id="pred" viewBox="63 191 58 48"></svg></section>
</div>
<p class="muted">两图是相同位置的局部放大。白色十字表示自动参考位置，蓝色虚线圈是第二轮搜索范围，橙圈标出选中的候选。</p>
<section id="answer" aria-live="polite"><output id="epe"></output><p id="reason"></p></section>
<p>两条轨迹在真实视频与重建视频上独立计算。跟踪器按历史位置和邻居的运动估计搜索中心，在半径 9 像素内做一对一分配。配对完成后才用白色十字计分。</p>
<p><strong>如何解读</strong>　16.184 像素衡量选中的两个终点相距多远。只换跟踪历史就能改变分数，因此不能把这个数直接当成图像把黑点画偏的距离。参考点也需要独立复核。</p>
</main>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id);
let historyType="cnn", picture="cnn";
function show(){
 const r=data.outcomes[historyType+"_history_"+picture+"_current"];
 const [x,y]=data.ref,[u,v]=r.xy,[a,b]=r.center;
 const lines='<path d="M '+(x-1.8)+' '+y+'h3.6 M '+x+' '+(y-1.8)+'v3.6" fill="none"';
 const cross=lines+' stroke="#18333b" stroke-width=".6"/>'+lines+' stroke="white" stroke-width=".32"/>';
 const gate='<circle cx="'+a+'" cy="'+b+'" r="9" fill="none" stroke="#053f9e" stroke-dasharray="1.4 1" stroke-width=".45"/><circle cx="'+a+'" cy="'+b+'" r=".52" fill="#053f9e"/>';
 const pick='<circle cx="'+u+'" cy="'+v+'" r="2.45" fill="none" stroke="#6d3013" stroke-width=".8"/><circle cx="'+u+'" cy="'+v+'" r="2.45" fill="none" stroke="#ffc657" stroke-width=".52"/>';
 for(const [id,k,overlay] of [['ref','ref',cross],['pred',picture,gate+pick+cross]]){
  el(id).innerHTML='<image x="-.5" y="-.5" width="240" height="320" href="data:image/png;base64,'+data.images[k]+'"/>'+(el('show').checked?overlay:'');
 }
 for(const mode of ['cnn','base']){
  el('h'+mode).setAttribute('aria-pressed',mode===historyType);
  el('i'+mode).setAttribute('aria-pressed',mode===picture);
 }
 el('tag').textContent=picture==='cnn'?'CNN 重建':'原模型重建';
 el('epe').textContent='终点误差 '+r.epe.toFixed(3)+' 像素';
 el('reason').textContent='离白色十字最近的候选距搜索中心 '+r.nearest_gate_distance.toFixed(2)+' 像素，'+
 (r.nearest_gate_distance>=9?'超出范围。跟踪器选中了上方另一个点。':'落在范围内。跟踪器这次选中了它。');
}
for(const mode of ['cnn','base']){
 el('h'+mode).onclick=()=>{historyType=mode;show()};
 el('i'+mode).onclick=()=>{picture=mode;show()};
}
el('show').onchange=show;show();
</script></html>"""
(out/'case71.html').write_text(s.replace('DATA_HERE',json.dumps(payload)))

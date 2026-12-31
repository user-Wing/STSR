"""Render a standalone HTML Pareto chart from graphs/stsr-v2/v6/pareto_data.json.
Only pairs with an actually measured speed and PSNR are plotted. Unpaired or
unmeasured runs are listed below the chart and never synthesized on the axes.
"""
import argparse, html, json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DEFAULT_DATA = HERE / 'graphs/stsr-v2/v6/pareto_data.json'
DEFAULT_OUT = HERE / 'graphs/stsr-v2/v6/pareto.html'


def esc(v):
    return html.escape(str(v), quote=True)


def fmt(v, digits=3):
    return '—' if v is None else f'{v:.{digits}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.data.read_text(encoding='utf-8'))
    payload = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    rows = []
    for p in data['points']:
        rows.append(
            '<tr>'
            f'<td><span class="dot" style="background:{family_color(p["family"])}"></span><b>{esc(p["id"])}</b></td>'
            f'<td>{esc(p["domain"])}</td><td class="num">{fmt(p["speed"],2)}×</td>'
            f'<td class="num">{fmt(p["psnr_mean"],3)}</td><td class="num">{fmt(p["psnr_overall"],3)}</td>'
            f'<td class="num">{fmt(p["psnr_min"],3)}</td><td class="num">{fmt(p.get("vmaf_mean"),2)}</td>'
            f'<td>{esc(p.get("timing", ""))}</td><td><code>{esc(p.get("config", ""))}</code></td>'
            f'<td><small>{esc(p.get("evidence", ""))}</small></td>'
            '</tr>')
    unpaired = []
    for p in data.get('unpaired', []):
        sp = '—' if p.get('speed') is None else f'{p["speed"]:.2f}×'
        unpaired.append(
            '<tr>'
            f'<td><b>{esc(p.get("id", ""))}</b></td><td>{esc(p.get("domain", ""))}</td>'
            f'<td>{esc(p.get("config", ""))}</td><td class="num">{sp}</td><td>{esc(p.get("psnr", ""))}</td>'
            f'<td>{esc(p.get("timing", ""))}</td><td><small>{esc(p.get("evidence", ""))}</small></td>'
            '</tr>')
    doc = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(data["title"])}</title>
<style>
:root{{--bg:#0c1220;--panel:#131c2e;--ink:#e9efff;--muted:#91a1be;--line:#293958;--accent:#58d6c5;--warn:#ffb454}}
*{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(1200px 700px at 15% -10%,#172744 0,var(--bg) 55%);color:var(--ink);font:15px/1.6 "Segoe UI",system-ui,sans-serif}}
main{{max-width:1480px;margin:auto;padding:28px 28px 64px}} h1{{font-size:27px;margin:0 0 4px;letter-spacing:.3px}} h2{{font-size:18px;margin:26px 0 10px}}
.sub{{color:var(--muted)}} .bar{{display:flex;gap:18px;flex-wrap:wrap;align-items:end;margin:16px 0}}
.card{{background:linear-gradient(180deg,#142036,#11192a);border:1px solid var(--line);border-radius:14px;box-shadow:0 12px 35px #0006}}
.chartwrap{{padding:14px 16px 8px;position:relative}} svg{{display:block;width:100%;height:auto;min-height:430px}}
select,button{{background:#182640;color:var(--ink);border:1px solid #3b5078;border-radius:8px;padding:7px 10px;font:inherit}}
button{{cursor:pointer}} .pill{{display:inline-flex;gap:6px;align-items:center;margin-right:14px;font-size:13px;color:var(--muted)}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;vertical-align:middle}}
.target{{color:var(--warn);font-weight:600}} .nodominated{{color:var(--accent)}}
#tip{{position:fixed;pointer-events:none;opacity:0;transition:opacity .08s;background:#0a1220f2;border:1px solid #49618a;border-radius:10px;padding:10px 13px;max-width:340px;z-index:10;font-size:13px;box-shadow:0 10px 30px #000a}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:14px 0}} .metric{{padding:14px 16px;border-radius:12px}}
.metric b{{font-size:23px;display:block}} .metric span{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.7px}}
.tablewrap{{overflow:auto;border:1px solid var(--line);border-radius:12px;background:#10192a}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid #24324e;vertical-align:top}} th{{color:#b7c7e4;background:#152139;position:sticky;top:0}}
.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} code{{font:12px/1.5 Consolas,monospace;color:#b9d6ff}} small{{color:#8fa2c0}} td b{{white-space:nowrap}}
.note{{border-left:3px solid var(--accent);padding:8px 14px;background:#112235;border-radius:0 8px 8px 0;color:#b9d3df}}
.controls{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:10px 0}}
</style></head><body><main>
<h1>{esc(data['title'])}</h1>
<div class="sub">右上更好：横轴为速度倍率，纵轴默认<b>全局样本加权总体 PSNR</b>（GPU Vulkan，10-bit YUV，不再用逐帧算术平均作判据）；可切换 VMAFx V1。只绘制同时实测了速度与指标的点；未配对数据保留在下方表格。</div>
<div class="metrics">
 <div class="metric card"><span>新判据目标</span><b class="target">≥ 50× 且 ≥ 50 dB</b><small>全局总体 PSNR≥50 dB + VMAFx V1≥95；右上目标区尚未同点达成</small></div>
 <div class="metric card"><span>当前 PSNR 前沿</span><b id="frontierBest">—</b><small id="frontierBestSub">—</small></div>
 <div class="metric card"><span>最速已测点</span><b id="fastest">—</b><small id="fastestSub">—</small></div>
</div>
<div class="controls">
 <label>纵轴指标 <select id="metric"><option value="psnr_overall" selected>全局总体 PSNR (dB，判据)</option><option value="psnr_mean">逐帧算术平均 PSNR（仅参考）</option><option value="vmaf_mean">VMAFx V1 均值 (仅已测点)</option></select></label>
 <span class="pill"><span class="dot" style="background:var(--accent)"></span>Pareto 前沿</span>
 <span class="pill"><span class="dot" style="background:var(--warn)"></span>目标线</span>
 <span class="sub" id="count"></span>
</div>
<div class="card chartwrap"><svg id="chart" viewBox="0 0 1180 650" role="img" aria-label="PSNR speed Pareto chart"></div></div>
<div id="tip"></div>
<div class="note">速度口径并不自动等价：T48 是写 P010 到磁盘的外部耗时；其余标明的 NUL streaming 为含分析窗口的后端外部墙钟。异构口径会在表格和悬停提示中明示。缺失 VMAFx 的配置不会在 VMAF 视图伪造分数。</div>
<h2>全部成对实测点（总体 PSNR 为质量判据；算术平均列仅保留作历史对照）</h2>
<div class="tablewrap"><table><thead><tr><th>ID / 系列</th><th>素材域</th><th class="num">倍率</th><th class="num">平均 PSNR</th><th class="num">总体 PSNR</th><th class="num">最低 PSNR</th><th class="num">VMAFx 均值</th><th>速度口径</th><th>配置</th><th>证据</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<h2>已测但未成对 / 待补 PSNR 的点</h2>
<div class="tablewrap"><table><thead><tr><th>ID</th><th>域</th><th>配置</th><th class="num">倍率</th><th>PSNR</th><th>口径</th><th>证据</th></tr></thead><tbody>{''.join(unpaired)}</tbody></table></div>
<script>
const DATA={payload};
const NS='http://www.w3.org/2000/svg';
const svg=document.getElementById('chart'), tip=document.getElementById('tip');
const ml=78,mr=42,mt=44,mb=72,W=1180,H=650;
const colors={{'RealESR causal reuse':'#64d8ff','RealESR + integer2 warp':'#58d6c5','RealESR + cross-ref':'#c792ea','RealESR + bicubic warp':'#7f9cff','RealESR + HLSL hybrid':'#ff8fab','Native-2 AnimeJaNai causal':'#7ee787','Native-2 OpenProteus causal':'#f6c177','model / shader standalone':'#ffb454'}};
function color(f){{return colors[f]||'#9fb3d1'}};
function el(n,a,text){{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(text!==undefined)e.textContent=text;svg.appendChild(e);return e}}
function render(){{
 const metric=document.getElementById('metric').value;
 const all=DATA.points.filter(p=>p.speed>0&&p[metric]!==null&&p[metric]!==undefined);
 all.sort((a,b)=>a.speed-b.speed);
 const maxSpeed=Math.max(DATA.target.speed+6,...all.map(p=>p.speed));
 const targetVal=metric==='vmaf_mean'?DATA.target.vmaf:DATA.target.psnr_overall;
 const maxVal=Math.max(targetVal+1,...all.map(p=>p[metric]));
 const minVal=Math.floor(Math.min(...all.map(p=>p[metric]))-1);
 const xMax=Math.ceil(maxSpeed/5)*5, xMin=0;
 const yMin=metric==='psnr_mean'?Math.floor(minVal):Math.max(0,Math.floor(minVal));
 const yMax=Math.ceil(maxVal);
 const x=v=>ml+(v-xMin)/(xMax-xMin)*(W-ml-mr), y=v=>H-mb-(v-yMin)/(yMax-yMin)*(H-mt-mb);
 svg.innerHTML='';
 const target=DONE;
 // target zone only meaningful on same unit metrics
 {{
  el('rect',{{x:x(DATA.target.speed),y:mt,width:x(xMax)-x(DATA.target.speed),height:y(targetVal)-mt,fill:'#ffb45412',stroke:'#ffb45455','stroke-dasharray':'5 5'}});
  el('line',{{x1:x(DATA.target.speed),y1:y(yMin),x2:x(DATA.target.speed),y2:y(yMax),stroke:'#ffb45488','stroke-dasharray':'6 6'}});
  el('line',{{x1:x(xMin),y1:y(targetVal),x2:x(xMax),y2:y(targetVal),stroke:'#ffb45488','stroke-dasharray':'6 6'}});
  el('text',{{x:x(DATA.target.speed)+8,y:mt+20,fill:'#ffb454','font-size':13,'font-weight':600}},'目标 50× / '+(metric==='vmaf_mean'?'VMAF 95':'总体 PSNR 50 dB'));
 }}
 for(let i=0;i<=6;i++){{
  const xv=xMin+(xMax-xMin)*i/6, px=x(xv);
  el('line',{{x1:px,y1:H-mb,x2:px,y2:H-mb+6,stroke:'#71809b'}});
  el('line',{{x1:px,y1:mt,x2:px,y2:H-mb,stroke:'#2a3852','stroke-width':1}});
  el('text',{{x:px,y:H-mb+25,fill:'#9fb0cd','text-anchor':'middle','font-size':12}},xv.toFixed(1)+'×');
 }}
 const ystep=yMax-yMin>20?5:2;
 for(let v=Math.ceil(yMin/ystep)*ystep;v<=yMax;v+=ystep){{
  const py=y(v);el('line',{{x1:ml,y1:py,x2:W-mr,y2:py,stroke:'#2a3852'}});el('line',{{x1:ml-6,y1:py,x2:ml,y2:py,stroke:'#71809b'}});
  el('text',{{x:ml-12,y:py+4,fill:'#a9bbd6','text-anchor':'end','font-size':12}},v);
 }}
 el('text',{{x:(ml+W-mr)/2,y:H-22,fill:'#c7d6ee','text-anchor':'middle','font-size':14}},'速度倍率（相对同窗 937.17 s 基线，越大越快 →）');
 el('text',{{x:20,y:(mt+H-mb)/2,fill:'#c7d6ee','text-anchor':'middle','font-size':14,transform:`rotate(-90 20 ${{(mt+H-mb)/2}})`}},metric==='vmaf_mean'?'VMAFx V1 均值（越大越好 ↑）':metric==='psnr_overall'?'全局总体 PSNR dB（判据 ↑）':'逐帧算术平均 PSNR（仅参考 ↑）');
 // Pareto frontier: no other point is >= in both with at least one strict.
 const nd=all.filter(a=>!all.some(b=>b!==a&&b.speed>=a.speed&&b[metric]>=a[metric]&&(b.speed>a.speed||b[metric]>a[metric])));
 nd.sort((a,b)=>a.speed-b.speed);
 if(nd.length>1)el('polyline',{{fill:'none',stroke:'#58d6c5','stroke-width':2.5,'stroke-dasharray':'7 6','stroke-linejoin':'round',points:nd.map(p=>`${{x(p.speed)}},${{y(p[metric])}}`).join(' ')}});
 for(const p of all){{
  const c=el('circle',{{cx:x(p.speed),cy:y(p[metric]),r:nd.includes(p)?7:5.5,fill:color(p.family),stroke:nd.includes(p)?'#eafffb':'#0c1220','stroke-width':nd.includes(p)?2:1.2,cursor:'pointer'}});
  const text=`${{p.id}}&#10;${{p.speed.toFixed(2)}}× · ${{p[metric].toFixed(3)}} dB&#10;${{p.timing}}`;
  const t=document.createElementNS(NS,'title');t.textContent=text.replace(/&#10;/g,'\\n');c.appendChild(t);
  c.addEventListener('mouseenter',ev=>{{tip.innerHTML=`<b>${{p.id}}</b><br>${{p.family}}<br>${{p.speed.toFixed(2)}}× · ${{p[metric].toFixed(3)}} dB<br><span style="color:#94a8c5">${{p.config}}<br>${{p.timing}}</span>`;tip.style.opacity=1}});
  c.addEventListener('mousemove',ev=>{{tip.style.left=Math.min(innerWidth-360,ev.clientX+14)+'px';tip.style.top=Math.min(innerHeight-130,ev.clientY+14)+'px'}});
  c.addEventListener('mouseleave',()=>tip.style.opacity=0);
  el('text',{{x:x(p.speed)+9,y:y(p[metric])-9,fill:nd.includes(p)?'#eafffb':'#b3c4df','font-size':11,'font-weight':nd.includes(p)?600:400,'pointer-events':'none'}},p.id);
 }}
 const best=nd.reduce((a,b)=>(a===null||b[metric]>a[metric]?b:a),null);
 document.getElementById('frontierBest').textContent=best?`${{best[metric].toFixed(3)}} dB`:'—';
 document.getElementById('frontierBestSub').textContent=best?`${{best.id}} · ${{best.speed.toFixed(2)}}×`: '—';
 const fast=all.reduce((a,b)=>(a===null||b.speed>a.speed?b:a),null);
 document.getElementById('fastest').textContent=fast?`${{fast.speed.toFixed(2)}}×`:'—';
 document.getElementById('fastestSub').textContent=fast?`${{fast.id}} · ${{fast[metric].toFixed(3)}} dB`:'—';
 document.getElementById('count').textContent=`绘制 ${{all.length}} / ${{DATA.points.length}} 个成对点；Pareto 前沿 ${{nd.length}} 个（${{nd.map(p=>p.id).join(' → ')}}）`;
}}
const DONE=null;
document.getElementById('metric').addEventListener('change',render);render();
</script></main></body></html>'''
    args.out.write_text(doc, encoding='utf-8')
    print(args.out)


def family_color(f):
    return {
        'RealESR causal reuse': '#64d8ff',
        'RealESR + integer2 warp': '#58d6c5',
        'RealESR + cross-ref': '#c792ea',
        'RealESR + bicubic warp': '#7f9cff',
        'RealESR + HLSL hybrid': '#ff8fab',
        'Native-2 AnimeJaNai causal': '#7ee787',
        'Native-2 OpenProteus causal': '#f6c177',
        'model / shader standalone': '#ffb454',
    }.get(f, '#9fb3d1')


if __name__ == '__main__':
    main()

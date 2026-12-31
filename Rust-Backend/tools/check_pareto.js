// Minimal DOM stub: executes the standalone chart script and verifies it draws.
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync('C:/Private/Open Source Projects/3fui-rs-extend/Rust-Backend/graphs/stsr-v2/v6/pareto.html', 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
function node(tag) { return { tag, attrs:{}, children:[], style:{}, innerHTML:'', textContent:'', value:'psnr_mean',
  setAttribute(k,v){this.attrs[k]=v}, appendChild(c){this.children.push(c); return c}, addEventListener(){}, }; }
const ids = {}; for (const id of ['chart','metric','tip','frontierBest','frontierBestSub','fastest','fastestSub','count']) ids[id]=node(id);
const document = { getElementById:id=>ids[id], createElementNS:(ns,tag)=>node(tag) };
const ctx = {document, console, Math, Number, String, Array, Object, innerWidth:1200, innerHeight:800};
vm.createContext(ctx); vm.runInContext(script, ctx);
const circles = ids.chart.children.filter(n=>n.tag==='circle');
const labels = ids.chart.children.filter(n=>n.tag==='text').map(n=>n.textContent);
console.log('circles', circles.length, 'count:', ids.count.textContent);
console.log('best:', ids.frontierBest.textContent, 'fastest:', ids.fastest.textContent, ids.fastestSub.textContent);
if (!circles.length) process.exit(1);

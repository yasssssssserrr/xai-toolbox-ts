// One rule for every page: is a method better than the reference map that knows only the location?
// Over all cases it needs a 95% interval of the paired difference (method - reference) that excludes 0.
(function(root){
// the tests that ask "does the model rely on it"; landing in a radiologist's box is not one of them
const FAITH=['road_gap','road','deletion','insertion'];
// stored scores describe the stored map only
const scored=m=>!m.upload&&!m.live;
// rewrite only on change, so a screen reader is not interrupted; no html hides the box
const show=(el,html)=>{el.hidden=!html;if(el.dataset.html!==html){el.dataset.html=html;el.innerHTML=html}};
const sign=better=>better==='higher'?1:-1;
const judge=(d,better)=>!d||d.lo==null||d.hi==null?null:d.lo*sign(better)>0&&d.hi*sign(better)>0?'better':d.lo*sign(better)<0&&d.hi*sign(better)<0?'worse':'unclear';
const one=(a,b,better)=>a==null||b==null?null:Math.abs(a-b)<1e-9?'same':(a-b)*sign(better)>0?'better':'worse';
const TEXT={better:'▲ better',worse:'▼ worse',unclear:'≈ no clear difference',same:'≈ same'};
const badge=v=>`<span class="v v-${v||'none'}">${TEXT[v]||'not tested'}</span>`;
// tests: [{label,here,all}] - "here" is this case, "all" is every case
function banner(tests,method,note){
 const here=tests.filter(t=>t.here);
 if(!here.length)return `<h2>Does the model rely on what this map marks?</h2><p><strong>Not tested.</strong> ${note}</p>`;
 const won=here.filter(t=>t.here==='better').length,clear=tests.filter(t=>t.all==='better').length;
 return `<h2>Does the model rely on what this map marks?</h2><p><strong>Here ${method} beats the location-only reference on ${won} of ${here.length} tests; across all cases it is clearly better on ${clear} of ${tests.length}.</strong> The tests hide or restore what the map marks and watch the model. ${note}</p>
 <ul class="tests">${tests.map(t=>`<li><b>${t.label}</b> here ${badge(t.here)} all cases ${badge(t.all)}</li>`).join('')}</ul>`}
// a map for display: its strongest point becomes 255
const stretch=map=>{const top=map.reduce((a,b)=>Math.max(a,b),0);return top?map.map(v=>Math.round(v*255/top)):map};
// the slice that shows most of the organ
const fullest=(mask,[Z,H,W])=>{const n=Array(Z).fill(0);mask.forEach((v,i)=>{if(v)n[Math.floor(i/(H*W))]++});return n.indexOf(Math.max(...n))};
const api={FAITH,scored,show,judge,one,badge,banner,stretch,fullest};
if(typeof module!=='undefined'){module.exports=api;return}
root.V=api;
// larger images on demand
for(const fig of document.querySelectorAll('.views figure')){const b=document.createElement('button');b.type='button';b.className='zoom';b.textContent='Enlarge';b.setAttribute('aria-pressed','false');
 b.onclick=()=>{const big=fig.classList.toggle('big');b.textContent=big?'Shrink':'Enlarge';b.setAttribute('aria-pressed',big)};fig.append(b)}
})(this);

// shared by the classification and detection pages; each sets window.PAGE
const X=window.XRAY,P=window.PAGE,$=id=>document.getElementById(id);
if(!X){document.querySelector('main').textContent='No results yet: run '+P.scripts+'.';throw new Error(P.dir+' data is missing')}
const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const stem=(f,i)=>`${f}_${i.replace('.png','')}`;
const loading={},S={method:X.methods[0][0]};
const names=Object.fromEntries(X.methods.map(m=>[m[0],m[1]])),ref='prior';
const load=id=>loading[id]??=new Promise((ok,fail)=>{const s=document.createElement('script');s.src=`${P.dir}/${id}.js?m=${X.methods.length}`; // a new method changes these files: skip the cached one

 s.onload=()=>{const v=window.XRAY_CASES[id];ok({ct:dec(v.ct),maps:Object.fromEntries(Object.entries(v.maps).map(([k,m])=>[k,V.stretch(dec(m))]))})};
 s.onerror=()=>{delete loading[id];s.remove();fail()};document.head.append(s)});
const fill=(sel,items)=>{sel.innerHTML=items.map(([v,t])=>`<option value="${v}">${t}</option>`).join('')};
const rec=()=>X.images[$('find').value][+$('img').value];
function draw(cv,d,boxes,map,aria,predicted){
 cv.width=cv.height=224;cv.setAttribute('aria-label',aria);
 const g=cv.getContext('2d'),im=g.createImageData(224,224),a=$('alpha').value/100,thr=+$('thr').value;
 for(let i=0;i<224*224;i++){const c=d.ct[i];let R=c,G=c,B=c;
  if(map&&map[i]>0&&map[i]>=thr*2.55){const h=map[i]/255*a;R=R*(1-h)+255*h;G=G*(1-h)+120*h;B=B*(1-h);}
  im.data.set([R,G,B,255],i*4);}
 g.putImageData(im,0,0);g.strokeStyle='#00ff00';g.lineWidth=1.5;
 for(const [x,y,w,h] of boxes)g.strokeRect(x,y,w,h);
 if(predicted){g.strokeStyle='#00e5ff';g.setLineDash([5,3]);g.strokeRect(...predicted);g.setLineDash([])}}
async function render(){
 const r=rec(),f=$('find').value,id=stem(f,r.image),m=S.method,thr=$('thr').value;
 $('thrOut').value=thr;$('alphaOut').value=$('alpha').value;$('mnote').textContent=X.methods.find(x=>x[0]===m)[2];
 const views=document.querySelector('.views');views.setAttribute('aria-busy','true');
 let d;try{d=await load(id)}catch(_){views.removeAttribute('aria-busy');V.show($('trust'),'');$('facts').textContent='Could not load this image.';return}
 if(rec()!==r||S.method!==m)return;
 views.removeAttribute('aria-busy');
 draw($('c0'),d,r.box,null,`${f} ${P.noun||'X-ray'} with box`,r.predicted);
 draw($('c1'),d,r.box,d.maps[m],`${names[m]} heat map for ${f}`,r.predicted);
 draw($('c2'),d,r.box,d.maps[ref],`${names[ref]} heat map for ${f}`,r.predicted);
 $('cap1').textContent=names[m];$('cap2').textContent=names[ref];
 const s=r.scores[m],b=r.scores[ref],pc=v=>(v*100).toFixed(0)+'%',two=v=>v.toFixed(2);
 $('facts').innerHTML=[[`${P.score} ${f}`,P.scoreText(r)],['Attribution inside the '+(P.region||'box'),`${pc(s.inside)} <small>vs ${pc(b.inside)} for the reference</small>`],
  ...X.metrics.filter(([k])=>V.FAITH.includes(k)).map(([k,label,better])=>[`${label}, ${better} is better`,`${two(s[k])} <small>vs ${two(b[k])} for the reference</small>`])
 ].map(([t,v])=>`<div><dt>${t}</dt><dd>${v}</dd></div>`).join('');
 const tests=X.metrics.filter(([k])=>V.FAITH.includes(k)).map(([k,label,better])=>({label,here:V.one(s[k],b[k],better),all:V.judge((X.stats.all.all[k][m]||{}).vs,better)}));
 V.show($('trust'),V.banner(tests,names[m],P.reference||'Reference: where boxes of this finding usually are.'));
 title();
 if(r.labels)labelChart(r,f)}
// every label of the classifier for the image on screen: its score, and Deep SHAP's total relevance for it
function labelChart(r,f){$('labels').innerHTML=labelTable(r.labels,f,'Model score')}
function labelTable(labels,picked,score){const rows=[...labels].sort((a,b)=>b.score-a.score),top=Math.max(...rows.map(l=>Math.abs(l.relevance)),1e-9);
 return `<table><thead><tr><th scope="col">Label</th><th scope="col">${score} (0.50 = detected)</th><th scope="col">Deep SHAP relevance</th></tr></thead><tbody>${rows.map(l=>{const w=Math.abs(l.relevance)/top*50;
  return `<tr${l.label===picked?' class="picked"':''}><th scope="row">${l.label}</th><td><span class="bar"><i style="width:${l.score*100}%"></i></span>${l.score.toFixed(2)}</td><td><span class="bar signed"><i class="${l.relevance<0?'neg':''}" style="width:${w}%;left:${l.relevance<0?50-w:50}%"></i></span>${l.relevance>0?'+':''}${l.relevance.toFixed(2)}</td></tr>`}).join('')}</tbody></table>`}
// the same chart averaged over the images the Local tab shows; an image boxed for two findings counts once
function labelSummary(key,found){const seen=new Map();
 for(const f of key==='all'?X.findings:[key])for(const r of X.images[f])if(r.labels&&(!found||r.detected))seen.set(r.image,r.labels);
 const all=[...seen.values()];if(!all.length)return'';
 const mean=(i,k)=>all.reduce((s,l)=>s+l[i][k],0)/all.length;
 return `<h3>Average over every label</h3><p class="note">${all.length} images: only those shown on the Local tab, not all boxed findings. Relevance is measured against 16 other X-rays, so it shows a pattern, not a probability. <a href="docs.html#labels">How to read this chart</a></p><div class="scroll">${labelTable(all[0].map((l,i)=>({label:l.label,score:mean(i,'score'),relevance:mean(i,'relevance')})),key,'Mean model score')}</div>`}
const num=v=>v==null?'n/a':v.toFixed(2);
const ci=s=>s.lo==null?num(s.mean):`${num(s.mean)} <small>[${num(s.lo)}, ${num(s.hi)}]</small>`;
// the browser tab names what is on screen
function title(){const g=!$('global').hidden,f=g?$('gfind').value:$('find').value;
 document.title=[f==='all'?'All findings':f,g?'all images':names[S.method]].join(' · ')+' | Veriscope'}
function tables(){
 const key=$('gfind').value,g=X.stats[key],found=$('gfound').checked,S_=found?g.found:g.all;
 let h=`<p class="note">${P.note(g,X.images[X.findings[0]].length)} Each value is a mean over patients with its 95% t-interval. "vs reference" is the per-patient difference to the reference map. These numbers describe this data only: no significance test was run.</p><p class="note"><strong>How to read:</strong> one table per test, one row per method. The first number is the method's average, the brackets show how uncertain it is. "vs reference" is the method minus the map that never looks at the image; if its brackets include 0, there is no clear difference. <a href="docs.html#scores">What each test means</a></p>`;
 if(!S_){$('gbody').innerHTML=h+'<p>The model detects none of these.</p>';return}
 for(const [m,label,better] of X.metrics){const rows=S_[m];
  h+=`<div class="scroll"><table><caption>${label} (${better} is better)</caption><thead><tr><th scope="col">Method</th><th scope="col">Patients</th><th scope="col">Mean [95% CI]</th><th scope="col">vs reference [95% CI]</th></tr></thead><tbody>${X.methods.map(([i,l])=>{const r=rows[i];return r?`<tr><th scope="row">${l}</th><td>${r.n}</td><td>${ci(r)}</td><td>${r.vs?ci(r.vs):'-'}</td></tr>`:`<tr><th scope="row">${l}</th><td colspan="3">n/a</td></tr>`}).join('')}</tbody></table></div>`}
 $('gbody').innerHTML=h+labelSummary(key,found)}
$('tables').innerHTML=`<label class="f" for="gfind">Finding</label><select id="gfind"></select><label style="display:flex;gap:8px;align-items:center;min-height:44px"><input type="checkbox" id="gfound"> ${P.foundLabel||'Only images where the model detects the finding'}</label><div id="gbody"></div>`;
fill($('gfind'),[['all','All findings'],...X.findings.map(f=>[f,f])]);$('gfind').onchange=$('gfound').onchange=()=>{tables();title()};if(P.allDetected)$('gfound').parentElement.style.display='none';tables();
const W=P.words||['detected','missed'];
 function images(){fill($('img'),X.images[$('find').value].map((r,i)=>[i,`${r.image.replace('.png','')} (${r.detected?W[0]:W[1]})`]));render()}
fill($('find'),X.findings.map(f=>[f,f]));$('find').onchange=images;$('img').onchange=render;$('alpha').oninput=$('thr').oninput=render;
S.method=chooser({current:S.method,show:m=>{S.method=m;tab(false);render()}});
function tab(g){$('local').hidden=g;$('global').hidden=!g;for(const [b,on] of [['t-local',!g],['t-global',g]]){$(b).setAttribute('aria-selected',on);$(b).tabIndex=on?0:-1}title();history.replaceState(null,'',location.pathname+(g?'#global':''))}
$('t-local').onclick=()=>tab(false);$('t-global').onclick=()=>tab(true);
document.querySelector('.tabs').onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){const g=$('t-local').getAttribute('aria-selected')==='true';tab(g);$(g?'t-global':'t-local').focus()}};
// narrow screens: the display card comes after the images, in the DOM too, so focus order matches what is seen
const narrow=matchMedia('(max-width:900px)'),display=$('alpha').closest('.card'),side=display.parentElement;
const place=()=>narrow.matches?document.querySelector('.legend').after(display):side.append(display);
narrow.addEventListener('change',place);place();
images();if(location.hash==='#global')tab(true);

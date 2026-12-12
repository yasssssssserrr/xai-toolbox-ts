// the choice bar shared by the three pages: problem type -> model -> explanation method
function chooser({methods,current,show}){
 const tasks=[['index.html','Segmentation','TotalSegmentator (nnU-Net, 3 mm)'],['xray.html','Classification','DenseNet121 (PadChest)'],['detect.html','Detection','YOLO26l (VinDr-CXR)']];
 const here=tasks.find(t=>location.pathname.endsWith(t[0]))||tasks[0];
 const form=document.getElementById('chooser'),opt=([v,t])=>`<option value="${v}">${t}</option>`;
 form.innerHTML=`<label class="f">Problem type<select name="task">${tasks.map(opt).join('')}</select></label>
 <label class="f">Model<select name="model"></select></label>
 <label class="f">Explanation method<select name="method"></select></label>
 <button class="primary">Show explanation</button>
 <p class="note" role="status">The button shows prepared results. Each problem type has one model in this version.</p>`;
 const {task,model,method}=form.elements;
 // another problem type has its own methods, so they are chosen after its page opens
 const sync=()=>{const t=tasks.find(x=>x[0]===task.value),same=t===here;
  model.innerHTML=opt([t[0],t[2]]);method.disabled=!same;
  method.innerHTML=same?methods.map(opt).join(''):opt(['','Choose after opening']);if(same)method.value=current};
 task.value=here[0];sync();
 task.onchange=sync;method.onchange=()=>{current=method.value};
 form.onsubmit=e=>{e.preventDefault();if(task.value===here[0])show(method.value);else location.href=task.value};
}

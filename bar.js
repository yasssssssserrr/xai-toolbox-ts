// the choice bar shared by the four pages: problem type -> model -> explanation method
// every page lists all methods, so the choice is complete before the button opens another page (test_toolbox.py keeps them current)
const METHODS={
"index.html":[["seg_gradcam","Seg-Grad-CAM"],["hirescam","HiResCAM"],["layercam","LayerCAM"],["integrated_gradients","Integrated Gradients"],["expected_gradients","Expected Gradients"],["occlusion","Occlusion (48 mm cubes)"]],
"xray.html":[["gradcam","Grad-CAM"],["finer_cam","Finer-CAM"],["integrated_gradients","Integrated Gradients"],["occlusion","Occlusion"],["lime","LIME"],["kernel_shap","KernelSHAP"],["deep_shap","Deep SHAP"]],
"detect.html":[["drise","D-RISE"],["occlusion","Occlusion"],["integrated_gradients","Integrated Gradients"],["gradcam","Grad-CAM"]],
"ultrasound.html":[["gradcam","Grad-CAM"],["integrated_gradients","Integrated Gradients"],["occlusion","Occlusion"]]
};
// returns the method this page should open with: the one asked for in the address, or its own default
function chooser({current,show}){
 const tasks=[['index.html','Segmentation','TotalSegmentator (nnU-Net, 3 mm)','layercam'],['xray.html','Classification','DenseNet121 (PadChest)','gradcam'],['detect.html','Detection','YOLO26l (VinDr-CXR)','drise'],['ultrasound.html','Ultrasound classification','USFM ViT-B (frozen) + linear layer','gradcam']];
 const here=tasks.find(t=>location.pathname.endsWith(t[0]))||tasks[0];
 const asked=new URLSearchParams(location.search).get('method');
 if(METHODS[here[0]].some(m=>m[0]===asked))current=asked;
 const form=document.getElementById('chooser'),opt=([v,t])=>`<option value="${v}">${t}</option>`;
 form.innerHTML=`<label class="f">Problem type<select name="task">${tasks.map(opt).join('')}</select></label>
 <label class="f">Model<select name="model"></select></label>
 <label class="f">Explanation method<select name="method"></select></label>
 <button class="primary">Show explanation</button>
 <p class="note">Prepared results. One model per problem type.</p>`;
 const {task,model,method}=form.elements;
 const sync=()=>{const t=tasks.find(x=>x[0]===task.value);
  model.innerHTML=opt([t[0],t[2]]);method.innerHTML=METHODS[t[0]].map(opt).join('');method.value=t===here?current:t[3]};
 task.value=here[0];sync();
 task.onchange=sync;method.onchange=()=>{if(task.value===here[0])current=method.value};
 form.onsubmit=e=>{e.preventDefault();if(task.value===here[0])show(method.value);else location.href=`${task.value}?method=${method.value}`};
 return current;
}

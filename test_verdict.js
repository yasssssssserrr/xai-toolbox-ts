// node test_verdict.js
const assert=require('assert'),{judge,one,banner,scored,show,stretch,fullest}=require('./verdict.js');
assert.strictEqual(judge({lo:.1,hi:.2},'higher'),'better');
assert.strictEqual(judge({lo:.1,hi:.2},'lower'),'worse');
assert.strictEqual(judge({lo:-.2,hi:-.1},'lower'),'better');
assert.strictEqual(judge({lo:-.1,hi:.1},'higher'),'unclear');
assert.strictEqual(judge({lo:null,hi:null},'higher'),null);
assert.strictEqual(judge(undefined,'higher'),null);
assert.strictEqual(one(.2,.5,'lower'),'better');
assert.strictEqual(one(.5,.5,'higher'),'same');
assert.strictEqual(one(null,.5,'higher'),null);
assert(banner([{label:'a',here:null,all:null}],'X','n').includes('Not tested'));
assert(banner([{label:'a',here:'better',all:'worse'}],'X','').includes('on 1 of 1 tests; across all cases it is clearly better on 0 of 1'));
assert.strictEqual(scored({}),true);
assert.strictEqual(scored({upload:'u1'}),false);
assert.strictEqual(scored({live:true}),false);
let writes=0;const el={dataset:{},set innerHTML(v){writes++}};
show(el,'a');show(el,'a');assert.strictEqual(writes,1);
show(el,'');assert(el.hidden);
assert.deepStrictEqual([...stretch(Uint8Array.of(0,11,22))],[0,128,255]);
assert.deepStrictEqual([...stretch(Uint8Array.of(0,0))],[0,0]);
assert.strictEqual(fullest(Uint8Array.of(0,0, 0,0, 1,0, 1,1),[4,1,2]),3); // the middle slices do not hold the organ
assert.strictEqual(fullest(Uint8Array.of(0,0),[2,1,1]),0);
console.log('verdict ok');

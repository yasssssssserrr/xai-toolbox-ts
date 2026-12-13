// node test_verdict.js
const assert=require('assert'),{judge,one,banner}=require('./verdict.js');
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
console.log('verdict ok');

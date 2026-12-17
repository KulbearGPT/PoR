(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const week = Number(document.querySelector('main').dataset.lesson);
  const links = [...document.querySelectorAll('.phases a')];
  function mark() {
    let active = links[0];
    for (const link of links) {
      if (document.querySelector(link.hash).getBoundingClientRect().top <= 85) active = link;
    }
    if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) active = links.at(-1);
    links.forEach(link => link === active ? link.setAttribute('aria-current','location') : link.removeAttribute('aria-current'));
  }
  window.addEventListener('scroll', mark, {passive:true});
  window.addEventListener('resize', mark);
  mark();

  function element(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  const key = n => 'wildfire-research-v1-'+n;
  function loadNotes(n) {
    try { return JSON.parse(localStorage.getItem(key(n))) || {}; }
    catch { return {}; }
  }
  // Previously saved work is read-only. The case file itself stays in memory.
  const saved = loadNotes(week);
  const notes = element('details');
  notes.className = 'previous-notes';
  notes.append(element('summary', 'Earlier notes for this week'));
  for (const entry of Object.values(saved)) {
    if (typeof entry?.value === 'string' && entry.value.trim()) {
      notes.append(element('strong',entry.label), element('p',entry.value));
    }
  }
  if (saved.rule) notes.append(element('p','Loss limit '+saved.rule.loss+', gain target '+saved.rule.gain+', '+saved.rule.metric+' of nine.'));
  if (notes.childElementCount > 1) $('report')?.append(notes);

  const host = $('demo');
  if (!host || week === 2) return;
  const topics = {1:'One location across three maps',3:'Grid alignment',4:'Satellite passes and forecasts',
    5:'Matched scores by fold',6:'A disputed detection',7:'Outages by period',8:'Fallback and uncertainty'};
  const choose = element('label','Open cases.json');
  const picker = element('input');
  picker.type='file';
  picker.id='case';
  picker.accept='.json';
  choose.htmlFor=picker.id;
  const heading = element('strong',topics[week]);
  const message = element('p','Optional · Choose cases.json from your student folder. It opens on this device.');
  message.setAttribute('role','status');
  const header = element('div');
  header.append(heading,choose,picker);
  header.className='file-select';
  host.classList.add('demo');
  const body=element('div');
  host.append(header,message,body);
  const controls=element('div'), display=element('div'), panel=element('div');
  display.className='maps';
  controls.id='controls';
  panel.id='readings';
  body.append(controls,display,panel);
  let data, point, state;
  const mean = xs => xs.reduce((a,b) => a+b,0)/xs.length;
  const ap = v => (v>0?'+':'')+v.toFixed(5);
  const methods = ['Stacked','Tuned + dropout','No dropout','No gate','Frozen fallback'];
  const years = ['2022–23','2016–17','2018–19','2020–21'];
  const missing = [[0,1], ...years.map((_,i)=>[1,i]), ...years.map((_,i)=>[2,i])];

  function validate(doc) {
    const valid = (a, n, ...tail) => n === undefined ? Number.isFinite(a) :
      Array.isArray(a) && a.length === n && a.every(v=>valid(v,...tail));
    if (doc?.format!=='wildfire-lab-1' || doc.maps?.length!==2 || !valid(doc.grids,3,1024) ||
        !valid(doc.folds,6) || !valid(doc.scores,3,6) || !valid(doc.tests,3,3) ||
        !valid(doc.outage,5,3,4) || !valid(doc.maxdiff)) throw Error('Case format');
    const extra = {evidence:[4,3136], paired:[3,6,2], lower:[5,9], gainLower:[5]};
    for (const [name, dims] of Object.entries(extra)) {
      if (name in doc && !valid(doc[name],...dims)) throw Error(name);
    }
    for (const m of doc.maps) {
      if (!Number.isInteger(m.event) || !/^\d{4}-\d\d-\d\d$/.test(m.day) ||
          !valid(m.box,4) || ![m.r,m.c,...m.box].every(Number.isInteger) ||
          !['fire','label','other','slots','baseline','concat','gone'].every(k=>valid(m[k],3136)))
        throw Error('Map format');
    }
  }
  function initialPoint(m) {
    const pin=loadNotes(1)['pin-cases'];
    if (!state.event && Array.isArray(pin) && pin.length===2 && pin.every(Number.isInteger) &&
      pin[0]>=m.r && pin[0]<m.r+56 && pin[1]>=m.c && pin[1]<m.c+56) return pin;
    const [r,c,h,w]=m.box;
    return [m.r+r+Math.floor(h/2),m.c+c+Math.floor(w/2)];
  }
  picker.onchange=async()=>{
    const file=picker.files[0];
    if (!file) return;
    picker.value='';
    picker.disabled=true;
    try {
      if (file.size>2000000) throw Error('Size');
      const doc=JSON.parse(await file.text());
      validate(doc);
      data=doc;
      state={event:0,layer:0,model:1,phase:0,mask:2,candidate:week===8?4:0};
      point=initialPoint(data.maps[0]);
      message.textContent='Course cases · Local file';
      render();
    } catch {
      data=null;
      for (const el of [controls,display,panel]) el.replaceChildren();
      message.textContent='Could not read this file. Choose cases.json from the English student folder.';
    } finally { picker.disabled=false; }
  };
  function options(name, labels) {
    const group=element('div');
    group.className='options';
    labels.forEach((label,i)=>{
      const button=element('button',label);
      button.type='button';
      button.dataset.pick=name+i;
      button.setAttribute('aria-pressed',String(state[name]===i));
      button.onclick=()=>{
        state[name]=i;
        if (name==='event') point=initialPoint(data.maps[i]);
        render();
        controls.querySelector('[data-pick="'+name+i+'"]').focus({preventScroll:true});
      };
      group.append(button);
    });
    controls.append(group);
  }
  function map(values,n,caption,m,phase=-1,track=false,kind='score') {
    const pane=document.createElement('div'), canvas=document.createElement('canvas');
    canvas.width=canvas.height=448;
    canvas.setAttribute('aria-label',caption);
    pane.append(canvas,caption);
    display.append(pane);
    const ctx=canvas.getContext('2d'), u=448/n;
    const colors=['#101f33','#153250','#2e446e','#574179','#8b4063','#c34d45','#e36a39','#f5903a','#ffb54c','#ffda67','#fff19c'];
    values.forEach((v,j)=>{
      ctx.fillStyle=kind==='gone' ? ['#101f33','#ffe3a0','#f46a39'][v] :
        kind==='slots' && v ? `hsl(173 67% ${24+v*1.36}%)` : colors[Math.round(10*v)];
      ctx.fillRect(j%n*u,Math.floor(j/n)*u,u,u);
    });
    ctx.strokeStyle='#c2ffed';ctx.lineWidth=1.5;
    if (phase>=0) {
      for(let j=phase;j<n;j+=4) {
        ctx.beginPath();ctx.moveTo(j*u,0);ctx.lineTo(j*u,448);
        ctx.moveTo(0,j*u);ctx.lineTo(448,j*u);ctx.stroke();
      }
    }
    if (m) {
      const [r,c,h,w]=m.box;
      ctx.setLineDash([7,4]);ctx.strokeRect(c*u,r*u,w*u,h*u);ctx.setLineDash([]);
    }
    if (!track) return;
    canvas.tabIndex=0;
    canvas.setAttribute('aria-label',caption+'. Click or use arrow keys to select a cell.');
    const y=point[0]-m.r,x=point[1]-m.c;
    ctx.strokeStyle='white';
    ctx.strokeRect(x*u,0,u,448);ctx.strokeRect(0,y*u,448,u);
    ctx.strokeStyle='#00ffde';ctx.lineWidth=3;ctx.strokeRect(x*u,y*u,u,u);
    function choose(y,x) {
      point=[m.r+Math.min(55,Math.max(0,y)),m.c+Math.min(55,Math.max(0,x))];
      const paneIndex = [...display.querySelectorAll('canvas')].indexOf(canvas);
      render();
      display.querySelectorAll('canvas')[paneIndex].focus({preventScroll:true});
    }
    canvas.onclick=e=>{
      const b=canvas.getBoundingClientRect();
      choose(Math.floor(n*(e.clientY-b.top)/b.height),Math.floor(n*(e.clientX-b.left)/b.width));
    };
    canvas.onkeydown=e=>{
      const d={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
      if (d) {e.preventDefault();choose(y+d[0],x+d[1]);}
    };
  }
  function table(title, headings, rows) {
    const table = document.createElement('table');
    table.createCaption().textContent = title;
    const header = table.createTHead().insertRow();
    const body = table.createTBody();
    function cell(parent, value, scope) {
      const el = document.createElement(scope ? 'th' : 'td');
      if (scope) el.scope = scope;
      el.textContent = value;
      parent.append(el);
    }
    headings.forEach(value => cell(header, value, 'col'));
    rows.forEach(values => {
      const row = body.insertRow();
      values.forEach((value,i) => cell(row, value, i===0?'row':''));
    });
    const holder = document.createElement('div');
    holder.className = 'readings';
    holder.append(table);
    return holder;
  }

  function locations() {
    if (week===4) {
      options('event',['Event 1','Event 2']);
      options('layer',['Satellite passes','Forecasts']);
    }
    const m=data.maps[state.event];
    const index=(point[0]-m.r)*56+point[1]-m.c;
    const [r,c,h,w]=m.box;
    const area = k => mean(m[k].filter((v,i)=>i%56>=c && i%56<c+w &&
      Math.floor(i/56)>=r && Math.floor(i/56)<r+h));
    const layers = week===1 ? [['fire','Today'],['baseline','Baseline score'],['label','Tomorrow']] :
      state.layer ? [['baseline','Baseline score'],['concat','Stacked score'],['label','Tomorrow']] :
      [['fire','S-NPP'],['other','NOAA-20'],['slots','GOES half-hours']];
    display.classList.add('trio');
    for (const [k,label] of layers) map(m[k],56,label,m,-1,true,k);
    panel.append(table('Event '+m.event+' · '+m.day+' · One cell',
      ['Row, col',...layers.map(x=>x[1])],
      [[point.join(', '),...layers.map(([k])=>['baseline','concat'].includes(k)?m[k][index].toFixed(3):m[k][index])]]));
    panel.append(element('p','Fixed window · Top row '+(m.r+r)+', left column '+(m.c+c)+', height '+h+', width '+w+'.'));
    if (week===1) {
      const button=element('button','Keep for week four');
      const result=element('span');
      result.setAttribute('role','status');
      function show(pin) { result.textContent='Saved cell ('+pin.join(', ')+')'; }
      const previous=loadNotes(1)['pin-cases'];
      if (Array.isArray(previous)) show(previous);
      button.onclick=()=>{
        try {
          const record=loadNotes(1);
          record['pin-cases']=point.slice();
          localStorage.setItem(key(1), JSON.stringify(record));
          show(point);
        } catch { result.textContent='Record the coordinates in your own notes.'; }
      };
      panel.append(button,result);
    } else {
      panel.append(table('Dashed window · '+h+' × '+w+' cells',
        ['Baseline mean','Stacked mean','Fraction detected tomorrow'],
        [['baseline','concat','label'].map(k=>area(k).toFixed(4))]));
    }
    panel.append(element('p','Select a cell on any map, or use the arrow keys. The crosshair moves across the same 56 × 56 crop. The dashed window stays fixed. Yellow marks detections or high scores.'+
      (week===4 && !state.layer?' Brighter teal means more half-hour intervals with a GOES detection.':'')));
  }
  function seams() {
    options('model',['Res18','Swin','Swin + detail path']);
    options('phase',['Aligned','Shift 1','Shift 2','Shift 3']);
    const z=data.grids[state.model], displayScores=z.map(x=>1/(1+Math.exp(-x)));
    map(displayScores,32,'Grid offset '+state.phase,null,state.phase);
    map(displayScores,32,'Same forecast, no grid');
    // Use every horizontal and vertical adjacent pair exactly once.
    const ratios=[0,1,2,3].map(phase=>{
      const groups=[[],[]];
      for (let j=0;j<z.length;j++) for (const stride of [1,32]) {
        const offset=Math.floor(j/stride)%32;
        if (offset) groups[+(offset%4===phase)].push(Math.abs(z[j]-z[j-stride]));
      }
      const within=mean(groups[0]);
      return within ? (mean(groups[1])/within).toFixed(2) : 'Undefined';
    });
    const values=table('Mean jump at grid lines divided by mean jump elsewhere',
      ['Aligned','Shift 1','Shift 2','Shift 3'],[ratios]);
    values.querySelector('tbody tr').children[state.phase].classList.add('selected');
    panel.append(values,element('p','The grid moves over a fixed 32 × 32 crop. Colors show sigmoid scores. The ratios use raw logits in both directions.'));
  }
  function folds() {
    const rows=data.folds.map((fold,i)=>{
      const [a,b,c]=data.scores.map(scores=>scores[i]);
      return [fold,a.toFixed(4),b.toFixed(4),c.toFixed(4),ap(c-a),ap(c-b)];
    });
    panel.append(table('Mean AP over both seeds in each shared fold',
      ['Fold','Base','Shuffled','Aligned','Aligned − Base','Aligned − Shuffled'],rows));
    if (data.paired) {
      const rows=[0,1].map(seed=>{
        const [a,b,c]=data.paired.map(scores=>scores[0][seed]);
        return [seed,a.toFixed(5),b.toFixed(5),c.toFixed(5),ap(c-a),ap(c-b)];
      });
      panel.append(table('Fold '+data.folds[0]+' · One pair per seed',
        ['Seed','Base','Shuffled','Aligned','Aligned − Base','Aligned − Shuffled'],rows));
    }
    panel.append(element('p','Both differences use unrounded scores. The notebook also includes six more folds for Base and Aligned.'));
  }
  function flags() {
    const names=['Keep all','Strict','Broad'];
    options('mask',names);
    const m=data.maps[1],gone=m.gone,j=gone.indexOf(2);
    map(gone.map(v=>+!!v),56,'Detected today only',null,-1,false,'gone');
    map(gone.map(v=>v>=4-state.mask?2:+!!v),56,'Excluded cells in orange',null,-1,false,'gone');
    const values=table('Pooled AP · Fixed Stacked scores across three full maps',
      ['Rule','Excluded','Retained','AP'],data.tests.map(([removed,kept,score],i)=>[names[i],removed,kept,score.toFixed(5)]));
    values.querySelector('tbody').children[state.mask].classList.add('selected');
    panel.append(values);
    if (j<0 || !data.evidence) return;
    for (const canvas of display.querySelectorAll('canvas')) {
      const ctx=canvas.getContext('2d');
      ctx.strokeStyle='#30ffdd';ctx.lineWidth=3;
      ctx.strokeRect(j%56*8-2,Math.floor(j/56)*8-2,12,12);
    }
    const labels=['Second VIIRS here','VIIRS within one cell','MODIS within one cell','Cloud'];
    const evidence=labels.filter((item,i)=>data.evidence[i][j]).join(', ');
    panel.append(element('p','Cyan square · Event 2, row '+(m.r+Math.floor(j/56))+', column '+(m.c+j%56)+
      '. Next-day evidence includes '+evidence+'. Only Broad excludes this cell.'));
  }
  function outage() {
    const label=element('label','Model ');
    const select=element('select');
    select.id='method';
    methods.forEach((name,index)=>select.add(new Option(name,index)));
    select.value=state.candidate;
    select.onchange=()=>{state.candidate=Number(select.value);render();$('method').focus({preventScroll:true});};
    label.append(select);
    controls.append(label);
    const i=state.candidate, v=data.outage[i];
    const gain=mean([v[0][0],v[0][2],v[0][3]]);
    const gaps=missing.map(([c,p])=>v[c][p]);
    const summary='Mean gain with additional VIIRS coverage '+ap(gain)+' AP. Mean gap across nine outages '+ap(mean(gaps))+' AP. Lowest gap in the nine outage comparisons '+ap(Math.min(...gaps))+' AP.';
    if (week===7) {
      panel.append(table('AP difference from baseline · Model minus baseline',
        ['Period','Archive','All extras off','Other VIIRS off'],
        [1,2,3,0].map(p=>[years[p],...v.map(row=>ap(row[p]))])),
        element('p',summary),element('p','To measure the cost of removing a sensor, subtract the Archive entry in the same row from the simulated gap. The archive already lacks the second VIIRS in 2016–17.'));
    } else {
      const bound=data.lower?.[i];
      panel.append(element('p','Frozen fallback · With all extras off, the largest absolute difference from the baseline across the stored window is '+data.maxdiff+'. This check uses a separate pair of outputs.'));
      const rows=missing.map(([c,p],j)=>[['Archive gap','All extras off','Other VIIRS off'][c],years[p],ap(gaps[j]),bound?ap(bound[j]):'—']);
      panel.append(table('AP differences from baseline · '+methods[i],
        ['Condition','Period','Gap','Lower bound'],rows),element('p',summary));
      if (bound && data.gainLower) {
        panel.append(element('p','Lowest individual bound '+ap(Math.min(...bound))+'. Lower bound on gain with coverage '+ap(data.gainLower[i])+'.'));
      } else panel.append(element('p','The current student pack includes the confidence bounds.'));
    }
  }
  function render() {
    for (const el of [controls,display,panel]) el.replaceChildren();
    ({1:locations,3:seams,4:locations,5:folds,6:flags,7:outage,8:outage})[week]();
  }
})();

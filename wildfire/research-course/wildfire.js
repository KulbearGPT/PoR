(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const week = Number(document.querySelector('main').dataset.lesson);
  const key = n => `wildfire-research-v1-${n}`;
  const fields = [...document.querySelectorAll('textarea')];
  const status = msg => document.querySelectorAll('.saved').forEach(s => s.textContent = msg);
  function loadNotes(n) {
    try { return JSON.parse(localStorage.getItem(key(n))) || {}; }
    catch { return {}; }
  }
  const notes = loadNotes(week);
  fields.forEach(field => {
    field.value = notes[field.id]?.value || '';
    field.addEventListener('input', () => {
      notes[field.id] = { label: field.labels[0].textContent, value: field.value };
      save();
    });
  });
  function save() {
    notes.title = document.querySelector('h1').textContent;
    try {
      localStorage.setItem(key(week), JSON.stringify(notes));
      status('Saved in this browser. Download your notes to take them to another device.');
    } catch { status('Browser storage is unavailable. Download this week’s notes before leaving.'); }
  }
  function download(all) {
    const lines = [];
    for (let i = 1; i <= 8; i++) {
      const data = i === week ? notes : loadNotes(i);
      if (i !== week && (!all || !data.title)) continue;
      lines.push(`Week ${i} · ${data.title || document.querySelector('h1').textContent}`);
      for (const source of ['practice','cases']) {
        if (data['observation-'+source]) lines.push(source+' · kept for week four · '+data['observation-'+source]);
        else if(data[source]) lines.push(source+' · last cell '+data[source].join(', '));
      }
      if (data.rule) lines.push(describeRule(data.rule));
      for (const field of fields) {
        const v = data[field.id];
        lines.push('', v?.label || field.labels[0].textContent, v?.value || '');
      }
      lines.push('');
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\r\n')], {type:'text/plain;charset=utf-8'}));
    a.download = 'Wildfire-' + (all ? 'research-log' : 'week-0'+week) + '.txt';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  $('export').onclick = () => download(false);
  $('all').onclick = () => download(true);
  const links = [...document.querySelectorAll('.phases a')];
  function mark() {
    let active = links[0];
    for (const link of links) if (document.querySelector(link.hash).getBoundingClientRect().top < 95) active = link;
    links.forEach(link => link === active ? link.setAttribute('aria-current','location') : link.removeAttribute('aria-current'));
  }
  window.addEventListener('scroll', mark, {passive:true});
  mark();

  const mean = xs => xs.reduce((a,b) => a+b,0)/xs.length;
  const seq = (n,f) => Array.from({length:n},(_,i) => f(i));
  const signed = v => (v>0?'+':'') + v.toFixed(4);
  const sigmoid = z => 1/(1+Math.exp(-z));
  const controls = $('controls'), display = $('display');
  const method = ['Stacked','Tuned + dropout','No dropout','No gate','Frozen fallback'];
  const years = ['2022–23','2016–17','2018–19','2020–21'];
  const state = {event:0, layer:0, forecast:0, phase:0, model:0, names:0, top:2, ref:0,
    mask:0, outage:0, candidate:0, gate:1, reveal:0, shift:4, order:[1,0,1,0]};
  function practice() {
    // Generated teaching examples. All case measurements come from the local file picker.
    const maps = [0,1].map(i => {
      const make = f => seq(56*56, j => f(Math.floor(j/56),j%56));
      const ridge = y => 25 + 6*Math.sin((y+i*7)/6) + i*5;
      const active = (y,x) => y>6 && y<49 && Math.abs(x-ridge(y))<3+(y%3);
      const fire = make((y,x) => +(active(y,x) && (y<23 || y>31)));
      const other = make((y,x) => +active(y,x-1));
      const label = make((y,x) => +active(y+1,x-4));
      const slots = make((y,x) => active(y,x-2) ? (y*3+x)%39+1 : 0);
      const baseline = make((y,x) => sigmoid(1.6-Math.abs(x-ridge(y)-2)*.4-(y>=23 && y<=31?3:0)));
      const concat = baseline.map((v,j) => (v + other[j]*.4 + slots[j]/60)/2);
      const gone = fire.map((v,j) => v&&!label[j] ? j%5===0 ? 3 : j%2===0 ? 2 : 1 : 0);
      return {r:30,c:31,fire,other,label,slots,baseline,concat,gone,
        box:i?[21,25,20,12]:[18,24,21,23]};
    });
    const grids = [0,1,2].map(m => seq(1024,j => {
      const y=Math.floor(j/32), x=j%32;
      const front=(a,b) => 2.6-.59*Math.abs(a-14-6*Math.sin(b/6));
      const block=mean(seq(16,k=>front(x-x%4+k%4,y-y%4+Math.floor(k/4))));
      return front(x,y)*[1,.1,.84][m]+block*[0,.9,.16][m]+.13*Math.sin(4*j);
    }));
    return {maps,grids,folds:[1,2,3,4,5,6],
      scores:[[.28,.31,.32,.4,.36,.33],[.27,.32,.29,.38,.35,.31],[.32,.33,.36,.39,.38,.34]],
      // A small fixed ranking for the mask exercise. 2 marks broad-only and 3 marks strict.
      tests:[0,1,2].map(m => {
        const labels=[3,1,2,1,0,1,2,0,1,0].filter(v => !m || v<4-m);
        const hits=[];
        labels.forEach((v,j) => { if(v===1) hits.push((hits.length+1)/(j+1)); });
        return [10-labels.length,labels.length,mean(hits)];
      }),
      outage:seq(5,i => [[.024+i*.003,-.022+i*.005,.032,.028],
        [-.02,-.03,-.014,-.01].map(v=>v*(1-i/4)),[.002*i,-.022+i*.005,.005,.004]]),
      maxdiff:0};
  }
  const example = practice();
  // Illustrative margins for the practice table. The case file supplies measured bounds.
  example.lower=example.outage.map(v=>missingRows(v));
  function missingRows(v) {
    return [v[0][1], ...v[1], ...v[2]].map((x,i)=>x===0?0:x-.003-(i%3)*.002);
  }
  example.gainLower=example.outage.map(v=>mean([v[0][0],v[0][2],v[0][3]])-.008);
  let data=example;
  const source = () => data===example ? 'practice' : 'cases';
  function initial() {
    const first = week===4 ? loadNotes(1) : notes;
    return first['pin-'+source()] || first[source()] || [58,65];
  }
  let point = initial();
  function validate(input) {
    function sameShape(a,b) {
      if (Array.isArray(b)) return Array.isArray(a) && a.length===b.length && b.every((v,i)=>sameShape(a[i],v));
      if (typeof b==='object') return a && Object.keys(b).every(k=>sameShape(a[k],b[k]));
      return Number.isFinite(a);
    }
    if (input?.format!=='wildfire-lab-1' || !sameShape(input,example)) throw Error('case format');
    const optional={
      paired:seq(3,()=>seq(6,()=>[0,0])), evidence:seq(4,()=>seq(3136,()=>0)),
      lower:seq(5,()=>seq(9,()=>0)), gainLower:seq(5,()=>0)
    };
    for(const [k,shape] of Object.entries(optional)) {
      if(k in input && !sameShape(input[k],shape)) throw Error('Invalid '+k);
    }
    for (const m of input.maps) {
      if (!Number.isInteger(m.event) || !/^\d{4}-\d\d-\d\d$/.test(String(m.day))) throw Error('event');
    }
  }
  if (week!==2) {
    $('case').onchange = async e => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        if(file.size>2000000) throw Error('size');
        const doc = JSON.parse(await file.text());
        validate(doc);
        data=doc; point=initial(); render();
        $('case-file').open=false;
        $('message').textContent='Cases loaded locally.';
      } catch {
        data=example; point=initial(); render();
        $('message').textContent='Choose cases.json from your English lab pack. Showing practice values.';
      }
      e.target.value='';
    };
    $('reset').onclick=()=>{data=example;point=initial();$('message').textContent='';render();};
  }
  function options(k,labels) {
    const group=document.createElement('div');
    group.className='options';
    labels.forEach((s,i)=>{
      const button=document.createElement('button');
      button.textContent=s;
      button.setAttribute('aria-pressed',String(state[k]===i));
      button.dataset.pick=k+i;
      button.onclick=()=>{state[k]=i;render();controls.querySelector(`[data-pick="${k+i}"]`).focus({preventScroll:true});};
      group.append(button);
    });
    controls.append(group);
  }
  function bars(labels,values) {
    const scale=Math.max(.0001,...values.map(Math.abs));
    display.innerHTML=labels.map((s,i)=>`<div class="bar"><span>${s}</span><div><i style="${values[i]<0?'right:50%;background:#ba5935':'left:50%'};width:${49*Math.abs(values[i])/scale}%"></i></div><b>${signed(values[i])}</b></div>`).join('');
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
      if(week===1){ notes[source()]=point;save(); }
      render();
      display.querySelector('canvas').focus({preventScroll:true});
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
  const missing = [[0,1], ...seq(4,i=>[1,i]), ...seq(4,i=>[2,i])];
  const outages = ['Archive gap','All extras off','Other VIIRS off'];
  const available = v => mean([v[0][0], v[0][2], v[0][3]]);
  const ap = v => (v>0?'+':'')+v.toFixed(5);
  const rowName = ([c,p]) => `${outages[c]} · ${years[p]}`;
  const describeRule = rule => `Loss limit ${rule.loss}, gain target ${rule.gain}, ${rule.metric} of nine`;
  const policy = $('policy');
  if (policy) {
    const prior = loadNotes(7).rule;
    const rule = notes.rule || prior || {loss:.005,gain:.010,metric:'worst'};
    policy.innerHTML = `<fieldset><legend>${week===7?'My week-seven rule':'Revisit my rule'}</legend>
      <label>Largest loss <input type="number" id="loss" min="0" max="1" step="any" required></label>
      <label>Minimum gain <input type="number" id="gain" min="0" max="1" step="any" required></label>
      <label>Judge by <select id="metric"><option value="worst">Worst of nine</option><option value="mean">Mean of nine</option></select></label>
      <button type="button" id="apply-rule">${week===7?'Save my rule':'Test this rule'}</button>
      <output id="policy-note"></output></fieldset>`;
    function fill(r) {
      for(const id of ['loss','gain','metric']) $(id).value = r[id];
    }
    fill(rule);
    policy.addEventListener('input', audit);
    $('policy-note').textContent = notes.rule ? 'Saved here · '+describeRule(rule) :
      prior ? 'From week seven · '+describeRule(prior) : 'Example only. Choose your own limits in AP units.';
    if (week===8 && prior) {
      const restore = document.createElement('button');
      restore.textContent = 'Use week-seven rule';
      restore.onclick = () => {fill(prior);$('apply-rule').click();};
      $('policy-note').before(restore);
    }
    $('apply-rule').onclick = () => {
      if (!$('loss').reportValidity() || !$('gain').reportValidity()) return;
      notes.rule = {loss:$('loss').valueAsNumber,gain:$('gain').valueAsNumber,metric:$('metric').value};
      save();
      $('policy-note').textContent = 'Applied · '+describeRule(notes.rule);
      render();
    };
    if(week===8) {
      const select = document.createElement('select');
      select.id = 'review-model';
      method.forEach((name, i) => select.add(new Option(name, i)));
      select.value='4';
      select.onchange = render;
      const label=document.createElement('label');
      label.append('Compare with baseline ',select);
      $('audit').before(label);
    }
  }
  function audit() {
    const index = week===7?state.candidate:Number($('review-model').value);
    const outlet = week===7?$('evidence-panel'):$('audit');
    const rule = notes.rule || loadNotes(7).rule || {loss:.005,gain:.01,metric:'worst'};
    const v=data.outage[index];
    const gaps=missing.map(([c,p])=>v[c][p]);
    const gain=available(v);
    const metric=rule.metric==='mean'?mean(gaps):Math.min(...gaps);
    const decision=(metric >= -rule.loss && gain >= rule.gain);
    function line(t) {
      const p=document.createElement('p');
      p.textContent=t;outlet.append(p);
    }
    outlet.replaceChildren();
    if ($('loss').valueAsNumber!==rule.loss || $('gain').valueAsNumber!==rule.gain || $('metric').value!==rule.metric) {
      line(week===7?'Select “Save my rule” to check the new limits.':'Select “Test this rule” to update the comparison.');
      return;
    }
    if (week===7 && !notes.rule) {
      line('Choose and save a rule above to test the nine differences.');
      return;
    }
    line(`${data===example?'Practice':'Local cases'} · ${method[index]}${week===7?' · '+describeRule(rule):''}`);
    const weakest = missing[gaps.indexOf(Math.min(...gaps))];
    const label = rule.metric==='mean'?'Mean AP gap':'Worst AP gap ('+rowName(weakest)+')';
    line(`${label} ${ap(metric)} · Gain ${ap(gain)}. ${decision?'Both targets met.':[metric < -rule.loss?'Loss exceeds your limit.':'',gain < rule.gain?'Gain falls short.':''].filter(Boolean).join(' ')}`);
    if(rule.metric==='mean') line('Lowest AP gap · '+rowName(weakest)+' · '+ap(Math.min(...gaps)));
    if(week===7) return;
    const bounds = data.lower?.[index], gainBound = data.gainLower?.[index];
    if(!bounds || gainBound===undefined) {
      line('This older case file has no confidence bounds. Open the updated cases.json or use the week-eight notebook.');
      return;
    }
    outlet.append(table('AP compared with baseline · Each lower bound must reach '+ap(-rule.loss),
      ['Outage and period','AP gap','Lower bound','Met limit?'],
      missing.map((row,j)=>[rowName(row),ap(gaps[j]),ap(bounds[j]),bounds[j]>=-rule.loss?'Yes':'No'])));
    const low=Math.min(...bounds);
    line(`Lowest bound · ${rowName(missing[bounds.indexOf(low)])} · ${ap(low)}. Gain bound ${ap(gainBound)}.`);
    line(`${bounds.filter(b=>b>=-rule.loss).length}/9 bounds meet the loss limit. The gain bound ${gainBound>=rule.gain?'meets':'falls short of'} your target. Decisions use unrounded values.`);
  }
  function inspectCell(s,m,index,track) {
    const panel=$('evidence-panel');
    const [r,c,h,w]=m.box;
    if (week===4) {
      panel.append(table(`Fixed window · row ${r+m.r}, column ${c+m.c} · ${h} × ${w}`,['Baseline mean','Stacked mean','Next-day fraction'],[
        ['baseline','concat','label'].map(k=>k==='label' && s.forecast!==2?'Reveal tomorrow':mean(m[k].filter((v,j)=>j%56>=c&&j%56<c+w&&Math.floor(j/56)>=r&&Math.floor(j/56)<r+h)).toFixed(4))
      ]));
      if (track) {
        const p=document.createElement('p');
        p.textContent='Crosshair · One cell. The window above matches my_center = None.';
        panel.append(p);
      }
      return;
    }
    const row = [point.join(', '),m.fire[index],s.forecast?m.baseline[index].toFixed(3):'Select Score',s.forecast===2?m.label[index]:'Select Tomorrow'];
    panel.append(table('Selected cell',['Row, col','Today','Score','Tomorrow'],[row]));
    const chosen=notes['pin-'+source()];
    const button=document.createElement('button');
    button.textContent='Keep for week four';
    button.onclick=()=>{
      notes['pin-'+source()]=point.slice();
      notes['observation-'+source()]=[m.event||'Practice',m.day||'',...row].join(' · ');
      save();
      render();
      $('evidence-panel').querySelector('button').focus({preventScroll:true});
    };
    const kept=document.createElement('span');
    kept.textContent=chosen ? ` Kept ${source()} cell (${chosen.join(', ')}).`:'';
    panel.append(button,kept);
  }

  function pairedTable(s,names) {
    const raw=data.paired;
    if(!raw && data!==example) return;
    const scores = raw ? raw.map(a=>a[0]) : data.scores.map((a,i)=>[a[0]-.004*(i+1),a[0]+.004*(i+1)]);
    const rows=[0,1].map(seed=>[seed,...scores.map(a=>a[seed].toFixed(5)),ap(scores[s.top][seed]-scores[s.ref][seed])]);
    $('evidence-panel').append(table(`Fold ${data.folds[0]} · ${names[s.top]} − ${names[s.ref]}`,['Seed',...names,'Gap'],rows));
  }

  function inspectFlag(s,gone) {
    if(s.mask!==2) return;
    const m=data.maps[1];
    const j=gone.indexOf(2);
    if (j<0) return;
    const row=m.r+Math.floor(j/56),col=m.c+j%56;
    const flags=data===example?[0,1,0,1]:data.evidence?.map(e=>e[j]);
    if(!flags) return;
    for (const canvas of display.querySelectorAll('canvas')) {
      const ctx=canvas.getContext('2d');
      ctx.strokeStyle='#30ffdd';ctx.lineWidth=3;
      ctx.strokeRect(j%56*8-2,Math.floor(j/56)*8-2,12,12);
    }
    const items=['Other VIIRS at this cell','VIIRS within one cell','MODIS within one cell','Cloud'];
    $('evidence-panel').append(table(`Cyan square · Row ${row}, column ${col} · Today 1, tomorrow 0`,
      ['Next-day evidence','Flag'], items.map((label,i)=>[label,flags[i]?'Yes':'No'])));
  }
  const panel=document.createElement('div');
  panel.id='evidence-panel';
  $('reading').after(panel);
  function render() {
    panel.replaceChildren();
    const s=state;
    $('origin').textContent=data===example ? 'Practice example · Illustrative values' : 'Course cases · Local file';
    controls.replaceChildren();display.replaceChildren();
    display.className=[1,3,4,6].includes(week)?'maps':'';
    let result='',key='';
    if(week===1 || week===4) {
      const first=week===1;
      if(!first) {
        options('event',['Event 1','Event 2']);
        options('layer',['S-NPP','NOAA-20','GOES']);
      }
      options('forecast',first?['Today','Score','Tomorrow']:['Baseline','Stacked','Tomorrow']);
      const m=data.maps[s.event];
      const source=['fire','other','slots'][s.layer];
      const label=['S-NPP','NOAA-20','GOES intervals'][s.layer];
      const index=(point[0]-m.r)*56+point[1]-m.c;
      const track=!s.event;
      map(m[source],56,label,m,-1,track,source);
      const target=s.forecast===2?'label':!first && s.forecast?'concat':'baseline';
      const title=target==='label'?'Tomorrow':target==='concat'?'Stacked score':'Baseline score';
      const visible=!first||s.forecast;
      if(visible)map(m[target],56,title,m,-1,track);
      else display.insertAdjacentHTML('beforeend','<div class="cover">Choose a cell and predict tomorrow’s label. Then reveal the score.</div>');
      if(data!==example)result+=`Event ${m.event} · ${m.day} · `;
      if(track)result+=`Row ${point[0]}, column ${point[1]} · ${label} ${m[source][index]}`+(visible?` · ${title} ${m[target][index].toFixed(target==='label'?0:3)}`:'');
      if(!first) {
        const [r,c,h,w]=m.box;
        const avg=mean(m[target].filter((v,j)=>j%56>=c && j%56<c+w && Math.floor(j/56)>=r && Math.floor(j/56)<r+h));
        result+=`${track?' · ':''}Window ${target==='label'?'positive fraction':'mean'} ${avg.toFixed(3)}`;
      }
      inspectCell(s,m,index,track);
      key='Each view shows 56 × 56 cells. Yellow marks detections or high scores. The dashed line bounds the fixed window. '+(track?'Click a map or use the arrow keys. Coordinates refer to the full grid. ':'')+(first?'Practice and local cases have separate pins.':'Brighter teal means more GOES half-hours with detections (0–48).');
    }
    if(week===2) {
      display.className='cards';
      s.order.forEach((v,i)=>{
        const card=document.createElement('div');
        card.className=v?'hit':'';
        card.innerHTML=`Rank ${i+1}<b>${v?'Detection':'Negative'}</b><button ${i?'':'disabled'}>Move up</button>`;
        card.querySelector('button').onclick=()=>{
          [s.order[i-1],s.order[i]]=[s.order[i],s.order[i-1]];
          s.reveal=0;render();
          display.querySelectorAll('button')[Math.max(1,i-1)].focus();
        };
        display.append(card);
      });
      options('reveal',['Hide AP','Check AP']);
      const reset=document.createElement('button');
      reset.textContent='Reset order';reset.onclick=()=>{s.order=[1,0,1,0];s.reveal=0;render();};
      controls.firstChild.append(reset);
      const ranks=[];
      s.order.forEach((v,j)=>{if(v)ranks.push(j+1);});
      result=s.reveal?`AP = (1/${ranks[0]} + 2/${ranks[1]}) ÷ 2 = ${((1/ranks[0]+2/ranks[1])/2).toFixed(3)}`:'Write the two precision fractions before checking AP.';
      key='Read left to right in rank order. Moving a card changes its place in the list.';
    }
    if(week===3) {
      options('model',['Forecast A','Forecast B','Forecast C']);
      options('phase',['Hide grid','Aligned','Shift 1','Shift 2','Shift 3']);
      options('names',['Blind view','Reveal names']);
      const z=data.grids[s.model],v=z.map(sigmoid);
      map(v,32,'Measurement grid',null,s.phase-1);
      map(v,32,'Unmarked forecast');
      const groups=[[],[]];
      for(let j=0;j<1024;j++)for(const stride of [1,32]){
        const offset=Math.floor(j/stride)%32;
        if(offset)groups[+(offset%4===s.phase-1)].push(Math.abs(z[j]-z[j-stride]));
      }
      result=s.phase?`Mean boundary jump ÷ interior jump = ${(mean(groups[1])/mean(groups[0])).toFixed(2)}`:'Find two sharp edges before adding the grid.';
      key='The 32 × 32 window stays fixed. The ratio uses raw logits in both directions. ';
      if(s.names)key+=data===example?'A is a smooth ridge, B uses block averages and C restores finer detail. Load the case file for actual network outputs.':'A is Res18, B is Swin and C is Swin with a detail path.';
    }
    if(week===5){
      const names=['Base','Shuffled','Aligned'];
      controls.append('First method');options('top',names);controls.append('Subtract');options('ref',names);
      const d=data.scores[s.top].map((v,i)=>v-data.scores[s.ref][i]);
      bars(data.folds.map(f=>'Fold '+f),d);
      result=`${names[s.top]} − ${names[s.ref]} · Mean AP difference ${signed(mean(d))}`;
      pairedTable(s,names);
      key='Each bar compares one split. In the case file each fold averages two paired seeds. Bar lengths scale to the largest absolute difference shown.';
    }
    if(week===6){
      options('mask',['Keep all','Strict','Broad']);
      const gone=data.maps[1].gone;
      map(gone.map(v=>+!!v),56,'Detected today only',null,-1,false,'gone');
      map(gone.map(v=>v>=4-s.mask?2:+!!v),56,'Flagged cells in orange',null,-1,false,'gone');
      inspectFlag(s,gone);
      const [removed,kept,ap]=data.tests[s.mask];
      result=`Excluded ${removed} · Retained ${kept} · Pooled AP ${ap.toFixed(4)}`;
      key=data===example?'The maps illustrate flag locations. Scores use a separate ten-cell ranking. Hits are at ranks 2, 4, 6 and 9. Strict removes rank 1. Broad also removes ranks 3 and 7.':'The maps show part of the second event. AP pools all three full 128 × 128 windows. Model scores stay fixed.';
    }
    if(week===7){
      options('outage',['Archive','All extras off','Other VIIRS off']);
      options('candidate',method);
      const v=data.outage[s.candidate][s.outage];
      bars(years,v);
      result=`${method[s.candidate]} − baseline · Worst AP difference ${signed(Math.min(...v))}`;
      const p=v.indexOf(Math.min(...v));
      result+=' · '+years[p]+' · Change from its own Archive '+ap(v[p]-data.outage[s.candidate][0][p]);
      key='The bars rescale. Compare the printed values for the same period. The other VIIRS was unavailable in 2016–17.';
      audit();
    }
    if(week===8){
      audit();
      options('gate',['All missing','Extras available']);
      const label=document.createElement('label');
      label.innerHTML=`Correction <input type="range" min="-20" max="20" value="${s.shift}" step="1">`;
      const slider=label.firstElementChild;
      const equation=document.createElement('output');
      slider.oninput=()=>{
        s.shift=+slider.value;
        const z=2+s.gate*s.shift/10;
        equation.textContent=`2 + ${s.gate} × (${(s.shift/10).toFixed(1)}) = ${z.toFixed(1)} · Display ${sigmoid(z).toFixed(3)}`;
      };
      controls.append(label,equation);slider.oninput();
      options('reveal',['Predict first','Compare outputs']);
      if(s.reveal){
        bars(method,data.outage.map(m=>mean([m[0][0],m[0][2],m[0][3]])));
        const original=seq(128*128,i=>2*Math.sin(i/13));
        const fallback=original.map(z=>z+0*s.shift/10);
        const max=data===example?Math.max(...original.map((z,i)=>Math.abs(fallback[i]-z))):data.maxdiff;
        result=`All extras off · Maximum absolute difference across 16,384 cells = ${max}`;
        key='The bars show mean AP gains over the baseline in periods with extra observations. The equality test uses a separate fixed window with all extras off.';
      }else key='The slider changes one illustrative logit. Predict the largest absolute difference over a full window with the gate closed.';
    }
    $('reading').textContent=result;
    $('key').textContent=key;
  }
  render();
})();

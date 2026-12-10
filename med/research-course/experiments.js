const archive = experimentData;
const panel = id => document.getElementById(id);
const signed = (value, digits = 3) => (value >= 0 ? '+' : '−') + Math.abs(value).toFixed(digits);

function buttons(id, action) {
  const choices = [...panel(id).querySelectorAll('button')];
  for (const choice of choices) {
    choice.addEventListener('click', () => {
      choices.forEach(button => button.setAttribute('aria-pressed', String(button === choice)));
      action(choice.dataset.choice);
    });
  }
}

function imageIn(figure, side, name, alt) {
  const item = figure.querySelector('[data-side="' + side + '"]');
  item.src = 'images/' + name + '.png';
  item.alt = alt;
}

function makeTable(caption, headers, rows) {
  const table = document.createElement('table');
  table.createCaption().textContent = caption;
  const header = table.createTHead().insertRow();
  for (const name of headers) {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.textContent = name;
    header.append(cell);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((value, i) => {
      const cell = i ? tr.insertCell() : document.createElement('th');
      if (!i) { cell.scope = 'row'; tr.append(cell); }
      cell.textContent = value;
    });
  }
  return table;
}

function bands() {
  const box = panel('bands');
  buttons('band-choice', value => {
    const manual = value === 'manual';
    const description = manual ? '人工描出的心肌' : '向外 ' + value + ' mm 的训练带';
    imageIn(box, 'right', manual ? 'manual-lesson5' : 'band' + value + '-lesson5', description);
    box.querySelector('figcaption').textContent = 'patient0004，同一帧。橙虚线为腔室描线，青实线为' + description + '。';
  });
  const boxOut = panel('paired').querySelector('.readout');
  function showBudget(b) {
    const result = archive.from_echo[b];
    const label = document.createElement('label');
    label.className = 'picker';
    label.textContent = '先看一组 ';
    const select = document.createElement('select');
    result.block.forEach((_, j) => select.add(new Option('训练组 ' + (j + 1), j)));
    label.append(select);
    const one = document.createElement('p');
    const update = () => one.textContent = '这组在 24 次检查上的平均配对差为 ' + signed(result.block[select.selectedIndex], 4) + ' Dice。';
    select.addEventListener('change', update);
    update();
    const expand = document.createElement('details');
    const toggle = document.createElement('summary');
    toggle.textContent = '揭开完整六组';
    const report = document.createElement('p');
    report.textContent = '各组差值依次为 ' + result.block.map(x => signed(x, 4)).join('、') +
      '。六组平均 ' + signed(result.avg, 4) + '，检查配对 95% 区间 [' +
      result.ci.map(x => signed(x, 4)).join(', ') + ']。';
    expand.append(toggle, report);
    boxOut.replaceChildren(label, one, expand);
  }
  buttons('pair-budget', value => showBudget(Number(value)));
  showBudget(2);
}

function factorial() {
  const box = panel('factor-frame');
  buttons('factor-supervision', value => {
    const suffix = value === 'fixed' ? '_fixed' : '';
    imageIn(box,'left','factor-reg' + suffix,'直接输出与设备参考');
    imageIn(box,'right','factor-structure' + suffix,'结构化输出与设备参考');
    box.querySelector('figcaption').textContent = '第 38 帧，六例训练。' +
      (suffix ? '两组都使用固定宽度监督。' : '两组都只使用真实标注。') + '橙虚线为设备参考，青实线为各自的预测。';
  });
  const result = panel('factor').querySelector('.readout');
  function show(b) {
    const f = archive.factor;
    const col = name => f[name][b].toFixed(4);
    const difference = name => {
      const gap = archive.gaps[name][b];
      return signed(gap.avg, 4) + ' [' + gap.ci.map(x => signed(x, 3)).join(', ') + ']';
    };
    result.replaceChildren(makeTable('A4C 心肌 Dice ↑，同一批 24 次留出检查',
      ['输出方式','仅真实标注','加固定宽度带'],
      [['直接输出',col('reg'),col('reg_fixed')],['结构化输出',col('structure'),col('structure_fixed')],
       ['两行之差与区间',difference('real'),difference('fixed')]]));
  }
  buttons('factor-budget', b => show(Number(b)));
  show(2);
}

function budgets() {
  let size = 0;
  const select = panel('rotation');
  const region = panel('budget').querySelector('.strips');
  function update() {
    const gallery = [];
    archive.selection[size][select.selectedIndex].forEach((included,j) => {
      if (!included) return;
      const item = document.createElement('figure');
      const img = document.createElement('img');
      img.src = 'images/anchors-' + j + '.png';
      img.alt = '同一次四腔心检查的五帧超声';
      img.width = 800; img.height = 160;
      const label = document.createElement('figcaption');
      label.textContent = archive.ids[j] + ' · 帧号 ' + archive.frames[j].join('、');
      item.append(img,label);
      gallery.push(item);
    });
    region.replaceChildren(...gallery);
  }
  buttons('train-budget', b => { size = Number(b); update(); });
  select.addEventListener('change',update);
  update();
}

function compareViews() {
  const box = panel('views');
  let view = 'A3C', method = 'continuous';
  const names = {nnunet:'原始 nnU-Net',width:'只标宽度',continuous:'三参数标定',
                 unet2d:'EchoXFlow 2D U-Net',unet3d:'EchoXFlow 3D U-Net',joint:'学习模型'};
  function show() {
    const v = archive.view.indexOf(view);
    const m = archive.methods.indexOf(method);
    imageIn(box,'left',view+'-reference',view+' 真实超声与设备描线');
    imageIn(box,'right',view+'-'+method,view+' 的'+names[method]+'与设备参考');
    box.querySelector('figcaption').textContent = archive.exam[v]+' · 第 '+archive.frame[v]+' 帧。橙虚线为设备参考，青实线为'+names[method]+'。';
    const [dice,hd,assd] = archive.values[v][m];
    panel('scores').querySelector('p').textContent = '本帧 Dice '+dice.toFixed(3)+'，HD95 '+hd.toFixed(2)+' mm，ASSD '+assd.toFixed(2)+' mm。';
  }
  buttons('which-view', key => { view = key; show(); });
  buttons('which-method', key => { method = key; show(); });
  show();
}

if (panel('bands')) bands();
if (panel('factor')) factorial();
if (panel('budget')) budgets();
if (panel('views')) compareViews();

if (panel('cohort')) {
  const names = ['原始 nnU-Net','nnU-Net 只标宽度','nnU-Net 三参数','EchoXFlow 2D U-Net','EchoXFlow 3D U-Net','学习模型'];
  const unit = ['Dice ↑','HD95 ↓（mm）','ASSD ↓（mm）'];
  function cohortMetric(k) {
    const rows = archive.cohort[k].map((values,j) => [
      names[j], ...values.map(x => x === null ? '—' : x.toFixed(k === 0 ? 3 : 2))
    ]);
    const target = panel('cohort').querySelector('.readout');
    target.replaceChildren(makeTable('六例预算 · '+unit[k]+' · 各次检查等权',
      ['方法','A4C（24）','A2C（26）','A3C（31）'], rows));
    if (k > 0) {
      const note = document.createElement('p');
      note.textContent = '原始 nnU-Net 的队列存档只报告 Dice。';
      target.append(note);
    }
  }
  buttons('which-metric', value => cohortMetric(Number(value)));
  cohortMetric(0);
}

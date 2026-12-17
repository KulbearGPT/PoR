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
      label.textContent = archive.ids[j].slice(-4) + ' · 帧号 ' + archive.frames[j].join('、');
      item.append(img,label);
      gallery.push(item);
    });
    const count = document.createElement('p');
    count.textContent = gallery.length + ' 次训练检查 × 每次 5 帧 = ' + (gallery.length * 5) + ' 帧' +
      (size === 2 ? '。六个轮换组都用这六次检查。' : '。');
    region.replaceChildren(count, ...gallery);
  }
  buttons('train-budget', b => { size = Number(b); update(); });
  select.addEventListener('change',update);
  update();
}

function compareViews() {
  const box = panel('views');
  let view = 'A3C', method = 'continuous';
  const names = {nnunet:'原始 nnU-Net',width:'只调宽度',continuous:'三参数标定',
                 unet2d:'EchoXFlow 2D U-Net',unet3d:'EchoXFlow 3D U-Net',joint:'学习模型'};
  function show() {
    const v = archive.view.indexOf(view);
    const m = archive.methods.indexOf(method);
    imageIn(box,'left',view+'-reference',view+' 真实超声与设备描线');
    imageIn(box,'right',view+'-'+method,view+' 的'+names[method]+'与设备参考');
    box.querySelector('figcaption').textContent = view+' · 第 '+archive.frame[v]+' 帧。橙虚线为设备参考，青实线为'+names[method]+'。';
    const [dice,hd,assd] = archive.values[v][m];
    const details = panel('scores');
    const prev = details.querySelector('table');
    if (prev) prev.remove();
    const first = archive.values[v][archive.methods.indexOf('continuous')];
    const last = archive.values[v][archive.methods.indexOf('joint')];
    const rows = ['Dice ↑','HD95 ↓','ASSD ↓'].map((label, k) => {
      const digits = k ? 2 : 4;
      return [label, first[k].toFixed(digits), last[k].toFixed(digits), signed(last[k]-first[k],digits)];
    });
    details.append(makeTable(view+' 第 '+archive.frame[v]+' 帧 · 学习模型减三参数标定 · 距离单位为毫米',
      ['指标','标定','学习模型','差值'],rows));
    panel('scores').querySelector('p').textContent = names[method]+' · Dice '+dice.toFixed(4)+'，HD95 '+hd.toFixed(2)+' mm，ASSD '+assd.toFixed(2)+' mm。';
  }
  buttons('which-view', key => { view = key; show(); });
  buttons('which-method', key => { method = key; show(); });
  show();
}

if (panel('budget')) budgets();
if (panel('views')) compareViews();

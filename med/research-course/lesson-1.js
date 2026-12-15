const stages = [...document.querySelectorAll('.phases a')];
function markStage() {
  let active = stages[0];
  for (const link of stages) {
    if (document.querySelector(link.hash).getBoundingClientRect().top <= 85) active = link;
  }
  for (const link of stages) {
    if (link === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll', markStage, { passive: true });
markStage();

const shiftButtons = document.querySelectorAll('[data-shift]');
function pixelRow(label, type, start, length) {
  const row = document.createElement('div');
  row.className = 'pixel-row';
  row.textContent = label;
  for (let index = 1; index <= 10; index++) {
    const cell = document.createElement('i');
    if (index >= start && index < start + length) cell.className = type;
    row.append(cell);
  }
  return row;
}

function drawOverlap(shift) {
  for (const button of shiftButtons) {
    button.setAttribute('aria-pressed', String(Number(button.dataset.shift) === shift));
  }
  for (const example of document.querySelectorAll('.pixel-example')) {
    const start = Number(example.dataset.start);
    const length = Number(example.dataset.length);
    const overlap = Math.max(0, length - shift);
    example.querySelector('.pixel-lines').replaceChildren(
      pixelRow('参考', 'reference', start, length),
      pixelRow('预测', 'prediction', start + shift, length)
    );
    example.querySelector('output').textContent =
      `重合 ${overlap} 格，Dice = 2 × ${overlap} ÷ (${length} + ${length}) = ${(overlap / length).toFixed(2)}`;
  }
}
for (const button of shiftButtons) {
  button.addEventListener('click', () => drawOverlap(Number(button.dataset.shift)));
}
drawOverlap(0);

const report = document.querySelector('#weekly-update');
const fields = [...report.querySelectorAll('textarea')];
const statusLine = report.querySelector('.saved');
const storageKey = 'med-research-course-lesson-1-weekly-update';
try {
  const draft = JSON.parse(localStorage.getItem(storageKey) || '{}');
  for (const field of fields) field.value = draft[field.name] || '';
  if (fields.some(field => field.value)) statusLine.textContent = '已恢复此浏览器中的第一课草稿。';
} catch {
  statusLine.textContent = '请在离开页面前下载提纲。';
}

report.addEventListener('input', () => {
  try {
    localStorage.setItem(storageKey, JSON.stringify(Object.fromEntries(new FormData(report))));
    statusLine.textContent = '已保存在此浏览器，换设备前请下载。';
  } catch {
    statusLine.textContent = '浏览器无法保存草稿，请下载提纲。';
  }
});

document.querySelector('#export-update').addEventListener('click', () => {
  const lines = ['Weekly Research Update · Med 科研课程第 1 课', '心室腔找准了，心肌呢？', ''];
  for (const field of fields) {
    const row = field.closest('.report-row');
    lines.push(row.querySelector('label').textContent + ' · ' + row.querySelector('small').textContent);
    lines.push(row.querySelector('p').textContent, field.value.trim(), '');
  }
  const link = document.createElement('a');
  const file = new Blob(['\uFEFF', lines.join('\r\n')], { type: 'text/plain;charset=utf-8' });
  link.href = URL.createObjectURL(file);
  link.download = 'Med-01-Weekly-Research-Update.txt';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

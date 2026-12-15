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

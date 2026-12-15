const field = document.querySelector('#ruler');
const target = field.querySelector('.probe');
const cross = field.querySelector('.cross');
const info = field.querySelector('output');
const packed = Uint8Array.from(atob(rulerData.mask), c => c.charCodeAt(0));
const [dy, dx] = rulerData.spacing;
let row = rulerData.row, col = rulerData.col;
function inside(y, x) {
  const i = y * 256 + x;
  return (packed[i >> 3] >> (7 - (i & 7))) & 1;
}
function measure() {
  const center = inside(row, col);
  let best = Infinity;
  for (let y = 0; y < 256; y++) {
    const ySquared = ((y - row) * dy) ** 2;
    if (ySquared >= best) continue;
    for (let x = 0; x < 256; x++) {
      if (inside(y, x) !== center) {
        best = Math.min(best, ySquared + ((x - col) * dx) ** 2);
      }
    }
  }
  const d = (center ? -1 : 1) * Math.sqrt(best);
  cross.style.left = ((col + 0.5) / 256 * 100) + '%';
  cross.style.top = ((row + 0.5) / 256 * 100) + '%';
  info.textContent = '第 ' + row + ' 行、第 ' + col + ' 列，' +
    (center ? '腔内' : '腔外') + '，d = ' + d.toFixed(3) + ' mm。' +
    (d > 0 && d <= 2 ? '这个中心落在 2 mm 带内。' : '这个中心在 2 mm 带外。');
}
target.addEventListener('click', event => {
  if (!event.detail) return;
  const box = target.getBoundingClientRect();
  col = Math.max(0, Math.min(255, Math.floor((event.clientX - box.left) * 256 / box.width)));
  row = Math.max(0, Math.min(255, Math.floor((event.clientY - box.top) * 256 / box.height)));
  measure();
});
target.addEventListener('keydown', event => {
  const directions = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
  if (!(event.key in directions)) return;
  event.preventDefault();
  const [y, x] = directions[event.key];
  row = Math.max(0, Math.min(255, row + y));
  col = Math.max(0, Math.min(255, col + x));
  measure();
});
measure();

document.getElementById('probe-reset').addEventListener('click', () => {
  row = rulerData.row;
  col = rulerData.col;
  measure();
});
document.getElementById('probe-right').addEventListener('click', () => {
  col = Math.min(255, col + 1);
  measure();
});

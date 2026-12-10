for (const figure of document.querySelectorAll('.viewer')) {
  const choices = JSON.parse(figure.dataset.choices);
  const groups = [...figure.querySelectorAll('fieldset')];
  const original = figure.querySelector('.original');
  const initial = courseImages['echo-raw'].src;
  function change() {
    const key = groups.map(group => group.querySelector('[aria-pressed="true"]').dataset.value).join('/');
    const item = courseImages[choices[key]];
    const overlay = figure.querySelector('.overlay');
    overlay.src = item.src;
    overlay.alt = item.alt;
    const raw = key.startsWith('camus/') ? 'camus-raw' : key === 'first' ? 'first-raw' : null;
    original.src = raw ? courseImages[raw].src : initial;
    original.alt = raw ? courseImages[raw].alt : '同一次检查、同一帧的四腔心原始灰阶图';
    figure.querySelector('figcaption').textContent = item.caption;
  }
  for (const group of groups) {
    group.addEventListener('click', event => {
      const selected = event.target.closest('button');
      if (!selected) return;
      for (const button of group.querySelectorAll('button')) {
        button.setAttribute('aria-pressed', String(button === selected));
      }
      change();
    });
  }
  change();
}
const note = document.querySelector('#decision');
if (note) {
  const key = 'med-research-course-' + location.pathname.split('/').pop();
  const status = note.parentElement.querySelector('.saved');
  try {
    const previous = localStorage.getItem(key);
    if (previous) {
      note.value = previous;
      status.textContent = '已恢复本机笔记';
    }
    note.addEventListener('input', () => {
      try {
        localStorage.setItem(key, note.value);
        status.textContent = '已保存在此浏览器';
      } catch {
        status.textContent = '本次页面内可用';
      }
    });
  } catch {
    status.textContent = '本次页面内可用';
  }
}

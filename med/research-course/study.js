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

const report = document.querySelector('#weekly-update');
const fields = [...report.querySelectorAll('textarea')];
const statusLine = report.querySelector('.saved');
const lessonNumber = document.querySelector('main').dataset.lesson;
const storageKey = `med-research-course-lesson-${lessonNumber}-weekly-update`;
try {
  const draft = JSON.parse(localStorage.getItem(storageKey) || '{}');
  for (const field of fields) field.value = draft[field.name] || '';
  if (fields.some(field => field.value)) statusLine.textContent = '已恢复此浏览器中的本课草稿。';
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

// Keep the original draft keys so returning students can reopen last week's work.
function previousNotes(n) {
  try {
    const draft = JSON.parse(localStorage.getItem('med-research-course-lesson-'+n+'-weekly-update') || '{}');
    const prediction = localStorage.getItem('med-research-course-lesson-'+n+'.html');
    const entries = [];
    if (prediction?.trim()) entries.push(['课前判断', prediction.trim()]);
    for (const field of fields) {
      const value = draft[field.name];
      if (typeof value === 'string' && value.trim()) {
        entries.push([field.closest('.report-row').querySelector('label').textContent.trim(),value.trim()]);
      }
    }
    return entries;
  } catch {
    return [];
  }
}

function showNotes(parent, title, entries) {
  if (!entries.length) return;
  const details = document.createElement('details');
  details.className = 'previous-notes';
  const summary = document.createElement('summary');
  summary.textContent = title;
  details.append(summary);
  for (const [label, text] of entries) {
    const line = document.createElement('p');
    const heading = document.createElement('strong');
    heading.textContent = label + '　';
    line.append(heading, text);
    details.append(line);
  }
  parent.after(details);
}

function refreshNotes() {
  document.querySelectorAll('.previous-notes').forEach(node => node.remove());
  const previous = Number(lessonNumber) - 1;
  if (previous) {
    showNotes(document.querySelector('#class a[href="#prediction"]').closest('p'),
      '查看第 '+previous+' 课的笔记', previousNotes(previous));
  }
  if (lessonNumber === '8') {
    const entries = previousNotes(1).filter(([label]) => label === '课前判断' || label === '研究问题');
    if (entries.length) showNotes(document.querySelector('#report h2'), '回看第一课的问题', entries);
  }
}
refreshNotes();
window.addEventListener('pageshow', refreshNotes);
window.addEventListener('storage', refreshNotes);

document.querySelector('#export-update').addEventListener('click', () => {
  const lines = [`Med 科研课程第 ${lessonNumber} 课`, document.querySelector('h1').textContent.trim(), ''];
  const prediction = document.querySelector('#decision').value.trim();
  if (prediction) lines.push('课前判断', prediction, '');
  for (const field of fields) {
    const row = field.closest('.report-row');
    lines.push(row.querySelector('label').textContent + ' · ' + row.querySelector('small').textContent);
    lines.push(row.querySelector('p').textContent, field.value.trim(), '');
  }
  const link = document.createElement('a');
  const file = new Blob(['\uFEFF', lines.join('\r\n')], { type: 'text/plain;charset=utf-8' });
  link.href = URL.createObjectURL(file);
  link.download = `Med-${lessonNumber.padStart(2, '0')}-Weekly-Research-Update.txt`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

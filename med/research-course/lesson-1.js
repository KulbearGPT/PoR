const phases = [...document.querySelectorAll('.phases a')];
const sections = phases.map(link => document.querySelector(link.hash));

function markSection() {
  let active = 0;
  sections.forEach((section, index) => {
    if (section.getBoundingClientRect().top <= 85) active = index;
  });
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) active = phases.length - 1;
  phases.forEach((link, index) => {
    if (index === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', markSection, { passive: true });
window.addEventListener('resize', markSection);
markSection();

const locate = document.querySelector('#locate');
locate.hidden = false;
locate.addEventListener('click', () => {
  const hidden = document.querySelector('#comparison').classList.toggle('hide-line');
  locate.textContent = hidden ? '显示定位线' : '隐藏定位线';
});

// A returning student may still have notes from the old worksheet.
function previousDraft() {
  const labels = { question: '研究问题', method: '我做了什么', evidence: '观察结果',
    problem: '遇到的问题', attempt: '尝试', next: '下一步' };
  try {
    const prediction = localStorage.getItem('med-research-course-lesson-1.html');
    const draft = JSON.parse(localStorage.getItem('med-research-course-lesson-1-weekly-update') || '{}');
    const notes = [['课前判断', prediction], ...Object.entries(labels).map(([key, label]) => [label, draft[key]])]
      .filter(([, value]) => typeof value === 'string' && value.trim());
    if (!notes.length) return;
    const details = document.createElement('details');
    details.className = 'previous-notes';
    const title = document.createElement('summary');
    title.textContent = '查看此前保存的第一课笔记';
    details.append(title);
    for (const [label, value] of notes) {
      const line = document.createElement('p');
      line.textContent = label + '　' + value;
      details.append(line);
    }
    document.querySelector('#report').append(details);
  } catch {
    // All lesson content is available without browser storage.
  }
}
previousDraft();

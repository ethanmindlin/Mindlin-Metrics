// Leaderboards on phones. A table with data-m="Rating|Offense/Pts|..." shows only its rank, name and those
// columns (plus the sorted one) at 600px and under; tapping a row lists the rest, and a "Sort by" menu reaches every
// column. Columns under a group heading are named "Group/Label". Wider screens show the plain table.
(function () {
  const phone = matchMedia('(max-width: 600px)');
  const text = el => el.textContent.replace(/[\u25B2\u25BC]/g, '').trim();

  function columns(table) {
    const heads = [...table.tHead.rows], groups = [];
    if (heads.length > 1) for (const th of heads[0].cells) for (let i = 0; i < th.colSpan; i++) groups.push(text(th));
    return [...heads[heads.length - 1].cells].map((th, i) => ({ th, group: groups[i] || '', label: text(th) }));
  }
  const name = c => (c.group ? c.group + '/' : '') + c.label;

  function setup(table) {
    table.dataset.ready = '1';
    const cols = columns(table), pins = table.dataset.m.split('|');
    const show = pins.map(p => cols.findIndex(c => name(c) === p)).filter(i => i > 1);
    const sorted = cols.findIndex(c => c.th.classList.contains('sorted'));
    // a column sorted from the menu takes the place of the middle one
    if (sorted > 1 && !show.includes(sorted)) { if (show.length > 2) show.splice(1, 1); show.push(sorted); show.sort((a, b) => a - b); }
    const last = Math.max(...show);
    cols.forEach((c, i) => {
      if (c.group) c.th.dataset.g = c.group.split(',')[0];
      if (i > 1 && !show.includes(i)) c.th.classList.add('m-hide');
      if (i === last) c.th.classList.add('m-last');
    });
    for (const tr of table.tBodies[0].rows) {
      [...tr.cells].forEach((td, i) => {
        if (i > 1 && !show.includes(i)) td.classList.add('m-hide');
        if (i === last) td.classList.add('m-last');
      });
      tr.classList.add('m-row');
      if (phone.matches) { tr.tabIndex = 0; tr.setAttribute('aria-expanded', 'false'); }
    }
    table.parentElement.classList.add('m-on');
    if (show.length < 3) table.parentElement.classList.add('m-two');

    const box = document.createElement('div'), label = document.createElement('label');
    const menu = document.createElement('select'), flip = document.createElement('button');
    box.className = 'm-sort';
    menu.className = 'form-select';
    cols.forEach((c, i) => {
      if (!c.th.classList.contains('sortable')) return;
      const o = new Option(c.label === '#' ? 'Rank' : c.group ? c.group + ': ' + c.label : c.label, i);
      o.selected = i === sorted;
      menu.add(o);
    });
    if (sorted < 0) menu.selectedIndex = -1;
    menu.onchange = () => cols[menu.value].th.click();
    flip.type = 'button';
    flip.textContent = sorted >= 0 && cols[sorted].th.textContent.includes('\u25B2') ? '\u25B2' : '\u25BC';
    flip.setAttribute('aria-label', 'Reverse the order');
    flip.onclick = () => { if (menu.value) cols[menu.value].th.click(); };
    label.append('Sort by', menu);
    box.append(label, flip);
    table.parentElement.before(box);
  }

  function toggle(tr) {
    const next = tr.nextElementSibling;
    if (next && next.classList.contains('m-detail')) {
      next.remove();
      tr.classList.remove('m-open');
      tr.setAttribute('aria-expanded', 'false');
      return;
    }
    const cols = columns(tr.closest('table')), row = document.createElement('tr'), td = document.createElement('td');
    const grid = document.createElement('div');
    row.className = 'm-detail' + (tr.classList.contains('aw-won') ? ' aw-won' : '');
    td.colSpan = [...tr.cells].filter(c => !c.classList.contains('m-hide')).length;
    grid.className = 'm-grid';
    let group = '';
    [...tr.cells].forEach((cell, i) => {
      if (i < 2 || !cell.classList.contains('m-hide')) return;
      if (tr.cells[1].querySelector('.m-only') && ['Team', 'Record', 'Season'].includes(cols[i].label)) return;   // under his name already
      if (cols[i].group !== group) {
        group = cols[i].group;
        const h = document.createElement('div');
        h.className = 'm-group';
        h.textContent = group;
        grid.append(h);
      }
      const item = document.createElement('div'), k = document.createElement('div'), v = document.createElement('div');
      if (cell.querySelector('.out-list, .qb-name') || (!cell.querySelector('.zsub') && cell.textContent.length > 14)) item.className = 'm-wide';
      k.className = 'm-k';
      k.textContent = cols[i].label;
      v.className = 'm-v';
      cell.childNodes.forEach(n => v.append(n.cloneNode(true)));
      item.append(k, v);
      grid.append(item);
    });
    td.append(grid);
    row.append(td);
    tr.after(row);
    tr.classList.add('m-open');
    tr.setAttribute('aria-expanded', 'true');
  }

  // long introductions fold to two lines
  function fold(head) {
    const ps = [...head.querySelectorAll(':scope > p.muted')];
    if (!ps.length || head.dataset.fold) return;
    head.dataset.fold = '1';
    head.classList.add('m-fold');
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'm-more';
    b.textContent = 'Read more';
    b.onclick = () => { b.textContent = head.classList.toggle('m-fold') ? 'Read more' : 'Show less'; };
    ps[ps.length - 1].after(b);
  }

  function scan() {
    document.querySelectorAll('table[data-m]:not([data-ready])').forEach(t => {
      setup(t);
      const head = t.closest('.card').querySelector('.card-head.col');
      if (head) fold(head);
    });
    document.querySelectorAll('.aw-intro').forEach(fold);
    // methodology table: each cell carries its heading, for the stacked phone layout
    document.querySelectorAll('table.aw-method:not([data-ready])').forEach(t => {
      t.dataset.ready = '1';
      const heads = [...t.tHead.rows[0].cells].map(text);
      for (const tr of t.tBodies[0].rows) [...tr.cells].forEach((td, i) => { td.dataset.l = heads[i]; });
    });
    // keep the open tab in view
    document.querySelectorAll('.tabs').forEach(t => {
      const a = t.querySelector('.tab.active');
      if (a && t.dataset.at !== a.textContent) {
        t.dataset.at = a.textContent;
        t.scrollLeft = a.offsetLeft - t.offsetLeft - (t.clientWidth - a.offsetWidth) / 2;
      }
    });
  }

  const row = e => phone.matches && !e.target.closest('a, button, select') && e.target.closest('table[data-m] tr.m-row');
  document.addEventListener('click', e => { const tr = row(e); if (tr) toggle(tr); });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const tr = row(e);
    if (tr) { e.preventDefault(); toggle(tr); }
  });
  new MutationObserver(scan).observe(document.documentElement, { childList: true, subtree: true });
  scan();
})();

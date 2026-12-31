// The address names the page (#nfl/rankings), so pages can be linked to and the back button works.
(function () {
  const NAV = { nba: 'nav', cbb: 'cbb_nav', nfl: 'nfl_nav', cfb: 'cfb_nav' };
  const send = (k, v) => Shiny.setInputValue(k, v, { priority: 'event' });
  let ready = false;

  function route() {
    const [sport, page] = location.hash.slice(1).toLowerCase().split('/');
    if (!ready || !NAV[sport]) return;
    send('sport', sport.toUpperCase());
    if (page) send(NAV[sport], page);
    window.scrollTo(0, 0);
  }
  addEventListener('hashchange', route);

  // a sport's own link opens the page it was last on, so the address is filled in once the tabs are drawn
  let last = '', drawn = null;
  function sync() {
    const tab = document.querySelector('.tab.active'), sport = document.querySelector('.sport.active');
    if (!tab || !sport) return;
    const at = tab.getAttribute('href'), bar = tab.parentElement;
    if (bar !== drawn) { drawn = bar; bar.scrollLeft = tab.offsetLeft - bar.offsetLeft - (bar.clientWidth - tab.offsetWidth) / 2; }     // keep the open tab in view
    if (at === last || !at.startsWith(sport.getAttribute('href'))) return;
    if (last || location.hash) history.replaceState(null, '', at);
    last = at;
    document.title = `${tab.textContent}, ${sport.textContent} | Mindlin's Metrics`;
    document.querySelector('meta[name="theme-color"]').content = getComputedStyle(document.body).getPropertyValue('--s').trim();     // the header itself is still fading to it
  }

  document.addEventListener('DOMContentLoaded', () => {
    new MutationObserver(sync).observe(document.querySelector('.site'), { childList: true, subtree: true });
    $(document).on('shiny:sessioninitialized', () => { ready = true; route(); });
    document.querySelector('.skip').addEventListener('click', e => { e.preventDefault(); document.getElementById('main').focus(); });
  });
})();

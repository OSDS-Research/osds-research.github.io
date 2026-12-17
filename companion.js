(() => {
  const menu = document.querySelector('.chapter-menu');
  document.addEventListener('click', event => {
    if (!menu.contains(event.target) || event.target.closest('a')) menu.open=false;
  });
  menu.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      menu.open=false;
      menu.querySelector('summary').focus();
    }
  });
  menu.addEventListener('focusout', event => {
    if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open=false;
  });
  document.getElementById('try-rotating').onclick=()=>{
    document.querySelector('[data-canyon-preset="prop2"]').click();
  };
  const editions=document.querySelectorAll('[data-cover]');
  function setCover(button) {
    document.getElementById('cover-art').src=button.dataset.cover;
    document.getElementById('cover').href=button.dataset.cover;
    editions.forEach(b=>b.setAttribute('aria-pressed',String(button===b)));
    const light=button.dataset.cover.includes('light');
    document.body.classList.toggle('iris',light);
    document.querySelector('.nav-brand img').src=light?'assets/icon-light.svg':'assets/icon.svg';
  }
  editions.forEach(b=>b.onclick=()=>setCover(b));
  if (new URLSearchParams(location.search).get('cover')==='dark') setCover(editions[1]);
  const panels = Array.from(document.querySelectorAll('details.outcome'));
  const toggle = document.querySelector('#reveal-all');
  function updateLabel() {
    toggle.textContent=panels.every(p=>p.open)?'Hide all results':'Show all results';
  }
  panels.forEach(p=>p.addEventListener('toggle',()=>{
    p.querySelector('summary').textContent=p.open?'Hide the result':'Reveal the result';
    updateLabel();
  }));
  toggle.onclick=()=>{
    const show=panels.some(p=>!p.open);
    panels.forEach(p=>p.open=show);
    updateLabel();
  };
  function openLinkedResult(){
    const row=document.getElementById(location.hash.slice(1));
    const panel=row?.querySelector(':scope > details.outcome');
    if(panel)panel.open=true;
  }
  window.addEventListener('hashchange',openLinkedResult);
  openLinkedResult();
  const link = document.querySelector('#try-prop');
  link.addEventListener('click', () => document.querySelector('[data-canyon-preset="prop1"]').click());
  document.querySelectorAll('[data-link]').forEach(b => b.onclick = () => shareOSDS(b, b.dataset.link));
  document.querySelectorAll('[data-channel]').forEach(b => b.onclick = () => {
    const source = b.dataset.channel;
    shareOSDS(b, '', new URLSearchParams({
      utm_source: source, utm_medium: source === 'email' ? 'email' : 'social', utm_campaign: 'osds_paper'
    }));
  });
})();
async function shareOSDS(button, id, parameters) {
  const url = new URL(location.protocol === 'file:' ? 'https://osds-research.github.io/' : location.href);
  // Do not include the incoming referrer, campaign or other private parameters.
  url.search = parameters || '';
  url.hash = id;
  const text = button.textContent;
  try {
    await navigator.clipboard.writeText(url.href);
    button.textContent = 'Copied!';
    setTimeout(() => button.textContent = text, 1600);
  } catch {
    window.prompt('Copy this view', url.href);
  }
}

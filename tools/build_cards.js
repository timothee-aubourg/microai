/* build_cards.js: draw the picture shown when a page of the course is shared (X, Mastodon, a chat app).

    node tools/build_cards.js        # writes docs/cards/01.jpg … 38.jpg, index.jpg, map.jpg

One 1200 × 630 image per chapter, in the look of the pages: the chapter's title, what it is about,
its part and its reading time. It needs Playwright and a Chromium (`npm i playwright` if missing).
tools/build_site.py points each page's link preview at these files. Re-run after changing a title,
a summary or the reading time. */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const DOCS = path.join(__dirname, '..', 'docs');
const OUT = path.join(DOCS, 'cards');

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch(process.env.CHROME ? { executablePath: process.env.CHROME, args: ['--headless=new'] } : {});
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1, colorScheme: 'light' });
  await page.goto('file://' + path.join(DOCS, 'glossary.html'));           // loads the style, the fonts and M
  await page.waitForFunction(() => window.M && M.chapters);
  const cards = await page.evaluate(() => M.chapters.map((c, i) => {
    const k = M.partOf(i + 1);
    return { file: c[0], name: String(i + 1).padStart(2, '0'), title: c[1], kicker: 'Chapter ' + (i + 1) + ' of ' + M.chapters.length + ' · ' + M.parts[k][1],
             foot: (M.minutes[i] || '?') + ' min read · runs on your phone', blurb: M.blurbs[i] };
  }));
  cards.forEach((c) => { c.q = c.blurb; });
  cards.push({ name: 'index', title: 'A language model you can hold in your head', kicker: 'A free course in 50 short chapters',
               q: 'Build a language model and the agent around it, from first principles, with experiments that run in your browser.', foot: 'Start with the map · 10 min' });
  cards.push({ name: 'map', title: 'The map of an agent', kicker: 'Start here',
               q: 'What is an agent made of, and which part do you need today?', foot: 'A live agent, every part on one page, three ways through' });

  for (const c of cards) {
    await page.evaluate((c) => {
      document.body.innerHTML = '';
      document.body.style.cssText = 'margin:0;width:1200px;height:630px;overflow:hidden';
      const card = M.el('div', { id: 'card', style: 'box-sizing:border-box;width:1200px;height:630px;padding:60px 76px 54px;display:flex;flex-direction:column;background:radial-gradient(110% 120% at 70% 30%,#14204A,#070D20 78%);color:#fff;font-family:var(--sans)' });
      card.append(
        M.el('div', { style: 'font-size:27px;color:#AEBBDD', html: '<b style="color:#fff;margin-right:22px">microAI</b>' }, c.kicker),
        M.el('h1', { text: c.title, style: 'font:700 ' + (c.title.length > 34 ? 72 : 84) + 'px/1.04 var(--sans);letter-spacing:-.022em;margin:52px 0 0;max-width:1000px;text-wrap:balance' }),
        M.el('p', { text: c.q, style: 'font:400 ' + (c.q.length > 120 ? 31 : 35) + 'px/1.42 var(--sans);margin:32px 0 0;max-width:980px;color:#DCE4FA' }),
        M.el('div', { text: c.foot, style: 'margin-top:auto;font-size:25px;font-weight:600;color:#FFB347' }));
      document.body.appendChild(card);
    }, c);
    await page.evaluate(() => document.fonts.ready);
    const fits = await page.evaluate(() => { const e = document.getElementById('card'); return e.scrollHeight <= 630; });
    if (!fits) console.warn('card ' + c.name + ' overflows: shorten its question or title');
    await page.locator('#card').screenshot({ path: path.join(OUT, c.name + '.jpg'), type: 'jpeg', quality: 86 });
  }
  await browser.close();
  console.log('drew ' + cards.length + ' cards into docs/cards/');
})();

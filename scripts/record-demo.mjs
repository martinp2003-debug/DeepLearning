/**
 * Record the README walkthrough into docs/media (demo.mp4, demo.gif). Needs ffmpeg.
 *   pnpm build && pnpm vite preview --port 5198 &
 *   node scripts/record-demo.mjs http://localhost:5198
 */
/* global document, addEventListener */
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium } from '@playwright/test'

const url = process.argv[2] ?? 'http://localhost:5198'
const out = new URL('../docs/media/', import.meta.url).pathname.replaceAll('%20', ' ')
const size = { width: 1440, height: 900 }

const browser = await chromium.launch()
const context = await browser.newContext({ viewport: size, colorScheme: 'light' })
await context.addInitScript(() => {
  localStorage.setItem('nn-dims:theme', 'light')
  localStorage.setItem('nn-dims:intro', '1')
  // Screen captures have no mouse pointer: draw one.
  addEventListener('DOMContentLoaded', () => {
    const c = document.createElement('div')
    c.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M4 2l15 11-7 1-4 7z" fill="#1e1e1e" stroke="#fff" stroke-width="1.6"/></svg>'
    Object.assign(c.style, { position: 'fixed', left: '0', top: '0', zIndex: '2147483647', pointerEvents: 'none', transform: 'translate(720px, 600px)' })
    document.documentElement.appendChild(c)
    addEventListener('mousemove', (e) => { c.style.transform = `translate(${e.clientX - 4}px, ${e.clientY - 2}px)` }, true)
    addEventListener('mousedown', () => c.firstChild.animate([{ scale: 1 }, { scale: 0.75 }, { scale: 1 }], 220), true)
  })
})
const page = await context.newPage()
page.setDefaultTimeout(10_000)
const id = (t) => page.getByTestId(t)
const hold = (ms) => page.waitForTimeout(ms) // the viewer needs time to read

let at = { x: 720, y: 600 }
async function glide(target) {
  await target.scrollIntoViewIfNeeded()
  const b = await target.boundingBox()
  const to = { x: b.x + b.width / 2, y: b.y + b.height / 2 }
  const from = at
  const steps = Math.max(12, Math.round(Math.hypot(to.x - from.x, to.y - from.y) / 28))
  for (let i = 1; i <= steps; i++) {
    const k = i / steps
    const e = k * k * (3 - 2 * k)
    await page.mouse.move(from.x + (to.x - from.x) * e, from.y + (to.y - from.y) * e)
    await hold(14)
  }
  at = to
}
async function click(target, after = 600) {
  await glide(target)
  await hold(150)
  await page.mouse.down()
  await page.mouse.up()
  await hold(after)
}
async function addLayer(button, query) {
  await click(button, 350)
  await page.keyboard.type(query, { delay: 70 })
  await hold(350)
  await page.keyboard.press('Enter')
  await hold(1100)
}

// Warm the cache, so the film does not open on "Loading 3D view". Then start as a first-time visitor.
await page.goto(`${url}/#/model`)
await id('network3d').waitFor()
await page.goto('about:blank')
await page.goto(url)
await page.evaluate(() => localStorage.removeItem('nn-dims:v1'))
await page.reload()
await page.evaluate(() => document.fonts.ready)

const frames = []
const dir = mkdtempSync(join(tmpdir(), 'nn-dims-demo-'))
const cdp = await context.newCDPSession(page)
cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
  const file = join(dir, `${String(frames.length).padStart(5, '0')}.jpg`)
  writeFileSync(file, Buffer.from(data, 'base64'))
  frames.push({ file, t: metadata.timestamp })
  void cdp.send('Page.screencastFrameAck', { sessionId })
})
await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: size.width, maxHeight: size.height })

// 1. Home: the known models, then one from nothing.
await hold(900)
await glide(id('preset-resnet50'))
await hold(700)
await glide(id('preset-yolov1'))
await hold(700)
await click(id('create-image'), 900)
await addLayer(id('add-first-layer'), 'conv')
await addLayer(id('add-layer'), 'maxpool')
await addLayer(id('add-layer'), 'flatten')
await addLayer(id('add-layer'), 'linear')
await hold(700)

// 2. A worked example travels through the network.
await click(id('home-link'), 500)
await click(id('preset-reference-cnn'), 1200)
await click(id('example-button'), 900)
await click(id('demo-play'), 300) // pause: step by hand
for (let i = 0; i < 9; i++) await click(id('demo-next'), i === 8 ? 1900 : 600)
await click(id('demo-close'), 300)

// 3. What happens at the end: the loss.
await click(id('home-link'), 500)
await click(id('preset-yolov1'), 1300)
await glide(id('label3d-loss'))
await hold(1600)
await click(id('label3d-loss'), 3000)

// 4. The math of one layer, then the inside of a block.
await click(id('home-link'), 500)
await click(id('preset-resnet50'), 1200)
await click(id('tab-table'), 600)
await click(page.locator('[data-testid^="result-row-"]').first(), 2600)
await click(page.locator('[data-testid^="inside-open-"]').first(), 3000)

await cdp.send('Page.stopScreencast')
const end = Date.now() / 1000
await browser.close()

// Frames come only when something changes: give each one its real duration.
const list = frames.map((f, i) => `file '${f.file}'\nduration ${Math.max(0.001, (frames[i + 1]?.t ?? end) - f.t).toFixed(4)}`)
writeFileSync(join(dir, 'list.txt'), [...list, `file '${frames.at(-1).file}'`].join('\n'))
const ffmpeg = (...args) => execFileSync('ffmpeg', ['-v', 'error', '-y', ...args], { stdio: 'inherit' })
ffmpeg('-f', 'concat', '-safe', '0', '-i', join(dir, 'list.txt'), '-vf', 'fps=25,format=yuv420p', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-movflags', '+faststart', join(out, 'demo.mp4'))
ffmpeg('-i', join(out, 'demo.mp4'), '-filter_complex', 'fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle', join(out, 'demo.gif'))
rmSync(dir, { recursive: true })
console.log(`${frames.length} frames, ${(end - frames[0].t).toFixed(1)} s`)

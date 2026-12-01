import puppeteer from 'puppeteer-core';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, '..');
const repoRoot = path.resolve(frontendDir, '..');
const outputDir = path.resolve(frontendDir, 'screenshots');

if (!fs.existsSync(outputDir)) {
  fs.mkdirSync(outputDir, { recursive: true });
}

function resolveChromePath() {
  if (process.env.CHROME_EXECUTABLE && fs.existsSync(process.env.CHROME_EXECUTABLE)) {
    return process.env.CHROME_EXECUTABLE;
  }
  const candidates = [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    process.env.LOCALAPPDATA
      ? path.join(process.env.LOCALAPPDATA, 'Google', 'Chrome', 'Application', 'chrome.exe')
      : '',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Chrome executable not found. Set CHROME_EXECUTABLE.');
}

async function waitForUrl(url, timeout = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    try {
      const res = await fetch(url);
      if (res.ok) return true;
    } catch {
      await new Promise((r) => setTimeout(r, 250));
    }
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function readFd001TestUnit1Cycles(limit = 3) {
  const filePath = path.join(repoRoot, 'CMAPSSData', 'test_FD001.txt');
  const lines = fs.readFileSync(filePath, 'utf-8').trim().split(/\r?\n/);
  const rows = [];
  for (const line of lines) {
    const parts = line.trim().split(/\s+/).map(Number);
    if (parts[0] === 1 && parts[1] <= limit) {
      rows.push({
        op1: parts[2],
        op2: parts[3],
        op3: parts[4],
        sensors: parts.slice(5, 26),
      });
    }
  }
  return rows;
}

async function setInputValue(page, selector, val) {
  await page.evaluate(
    (sel, v) => {
      const el = document.querySelector(sel);
      if (!el) throw new Error(`Missing element ${sel}`);
      const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
      setter.call(el, String(v));
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    },
    selector,
    val
  );
}

async function run() {
  const chromePath = resolveChromePath();
  console.log(`[live-capture] Chrome: ${chromePath}`);

  const pythonExe = process.env.PYTHON_EXECUTABLE || 'python';
  const apiServer = spawn(
    pythonExe,
    ['-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000'],
    { cwd: repoRoot }
  );
  apiServer.stderr.on('data', (d) => process.stderr.write(`[api] ${d}`));

  const viteBin = path.resolve(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js');
  const viteServer = spawn(
    process.execPath,
    [viteBin, 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'],
    { cwd: frontendDir, env: { ...process.env, NODE_ENV: 'production' } }
  );
  viteServer.stderr.on('data', (d) => process.stderr.write(`[vite] ${d}`));

  try {
    await waitForUrl('http://127.0.0.1:8000/api/v1/health', 30000);
    await waitForUrl('http://127.0.0.1:4173', 20000);
    console.log('[live-capture] FastAPI (8000) and Vite preview (4173) are both healthy.');

    const browser = await puppeteer.launch({
      executablePath: chromePath,
      headless: 'new',
      args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-gpu', '--disable-dev-shm-usage'],
    });
    const page = await browser.newPage();

    // 1. Desktop 1440: Load Live Prediction workspace, add 3 authentic FD001 Unit 1 cycles, run real inference
    await page.setViewport({ width: 1440, height: 900 });
    await page.goto('http://127.0.0.1:4173/?view=live-prediction&dataset=FD001', { waitUntil: 'networkidle0' });
    await page.waitForFunction(
      () => document.querySelector('[data-testid="api-status-badge"]')?.textContent?.includes('connected'),
      { timeout: 10000 }
    );

    const cycles = readFd001TestUnit1Cycles(3);
    for (const row of cycles) {
      await setInputValue(page, '#input-live-op_setting_1', row.op1);
      await setInputValue(page, '#input-live-op_setting_2', row.op2);
      await setInputValue(page, '#input-live-op_setting_3', row.op3);
      for (let i = 0; i < 21; i++) {
        await setInputValue(page, `#input-live-sensor_${i + 1}`, row.sensors[i]);
      }
      await page.click('#btn-submit-cycle');
      await new Promise((r) => setTimeout(r, 150));
    }

    await page.click('#btn-predict-rul');
    await page.waitForSelector('[data-testid="predicted-rul-headline"]', { timeout: 20000 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await new Promise((r) => setTimeout(r, 300));

    // Top view at 1440x900
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-desktop-1440.png'), fullPage: false });

    // Result view
    await page.evaluate(() => {
      document.querySelector('[data-testid="prediction-result-panel"]')?.scrollIntoView({ behavior: 'instant', block: 'start' });
    });
    await new Promise((r) => setTimeout(r, 250));
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-result-desktop-1440.png'), fullPage: false });

    // History table + Cycle Inspector view
    await page.click('button[aria-label="Inspect cycle 1"]');
    await page.waitForSelector('[data-testid="cycle-detail-inspector"]', { timeout: 5000 });
    await page.evaluate(() => {
      document.querySelector('[aria-label="Engine observation history table"]')?.scrollIntoView({ behavior: 'instant', block: 'start' });
    });
    await new Promise((r) => setTimeout(r, 250));
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-history-desktop-1440.png'), fullPage: false });

    // Desktop 1280x800
    await page.setViewport({ width: 1280, height: 800 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await new Promise((r) => setTimeout(r, 250));
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-desktop-1280.png'), fullPage: false });

    // Tablet 768x1024
    await page.setViewport({ width: 768, height: 1024 });
    await new Promise((r) => setTimeout(r, 250));
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-tablet-768.png'), fullPage: false });

    // Mobile 390x844
    await page.setViewport({ width: 390, height: 844 });
    await new Promise((r) => setTimeout(r, 250));
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-mobile-390.png'), fullPage: false });

    // FD002 6-Regime Presets view (desktop 1440)
    await page.setViewport({ width: 1440, height: 900 });
    await page.goto('http://127.0.0.1:4173/?view=live-prediction&dataset=FD002', { waitUntil: 'networkidle0' });
    await page.waitForFunction(
      () => document.querySelector('[aria-label="Frozen operating regime presets"]'),
      { timeout: 10000 }
    );
    await new Promise((r) => setTimeout(r, 300));
    await page.screenshot({ path: path.join(outputDir, 'live-prediction-fd002-regime-1440.png'), fullPage: false });

    await browser.close();
    console.log('[live-capture] Captured all 6 Live Prediction responsive screenshots.');
  } finally {
    viteServer.kill();
    apiServer.kill();
  }
}

run().catch((err) => {
  console.error('[live-capture] Error:', err);
  process.exit(1);
});

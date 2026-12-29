import { expect, test } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { unzipSync } from 'fflate'

test('the home page and every recorded tab work without the engine', async ({ page }) => {
  const problems: string[] = []
  page.on('pageerror', e => problems.push(e.message))
  await page.goto('/')
  await expect(page.locator('.field-plot > i')).toHaveCount(157)
  await page.getByLabel('Decision threshold for predicting survival').fill('0.9')
  await expect(page.locator('.field-read')).toContainText('from 90% upward')
  await expect(page.locator('footer')).toContainText('Developed by Kopila Devkota')
  for (const sample of ['titanic', 'bank', 'penguins', 'sales']) {
    await page.goto('/#lab')
    await page.getByLabel('Table').selectOption(sample)
    for (const tab of ['Data', 'Decisions', 'Models', 'Results', 'Predict', 'Explain', 'Trust', 'Export']) {
      await page.getByRole('tab', { name: tab, exact: true }).click()
      await expect(page.locator('[role=tabpanel] h3').first()).toBeVisible()
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${sample} ${tab} fits`).toBe(true)
    }
  }
  expect(problems).toEqual([])
})

test('the tour visits every stop', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Take the two-minute tour' }).click()
  for (let i = 0; i < 10; i++) {
    await expect(page.locator('.spot')).toHaveCount(1)
    await page.getByRole('button', { name: 'Next' }).click()
  }
  await page.getByRole('button', { name: 'Finish' }).click()
  await expect(page.locator('.tour')).toHaveCount(0)
})

test('the live engine trains, answers, predicts, verifies and exports in the browser', async ({ page }) => {
  const outside: string[] = []
  page.on('request', r => { if (!r.url().startsWith('http://localhost:4199') && !r.url().startsWith('blob:')) outside.push(r.url()) })
  await page.goto('/#lab')
  await page.locator('.toolbar input[type=file]').setInputFiles({ name: 'insurance.csv', mimeType: 'text/csv', buffer: readFileSync('../datasets/titanic.csv') })
  await expect(page.locator('.turn.agent').last()).toContainText('insurance.csv is loaded', { timeout: 90_000 })
  const ask = async (question: string) => {
    const count = await page.locator('.turn.agent').count()
    await page.getByLabel('Your question').fill(question)
    await page.getByRole('button', { name: 'Ask', exact: true }).click()
    await expect(page.locator('.turn.agent')).toHaveCount(count + 1, { timeout: 120_000 })
    await expect(page.locator('.thinking')).toHaveCount(0, { timeout: 120_000 })
    return page.locator('.turn.agent').last().innerText()
  }
  expect(await ask('average fare by class')).toContain('highest for First')
  await page.getByRole('button', { name: 'Train', exact: true }).click()
  await expect(page.locator('.verdict')).toContainText('ROC AUC', { timeout: 150_000 })
  expect(await ask('why did you drop alive')).toContain('answer leak')
  expect(await ask('explain row 5')).toContain('Test row 5')

  await page.getByRole('tab', { name: 'Predict' }).click()
  await page.locator('#new-rows').setInputFiles({ name: 'new.csv', mimeType: 'text/csv', buffer: readFileSync('../datasets/titanic.csv') })
  await expect(page.getByText('of predictions were right')).toBeVisible({ timeout: 60_000 })
  const saving = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download all predictions' }).click()
  const table = readFileSync(await (await saving).path(), 'utf8').trim().split('\n')
  expect(table).toHaveLength(892)
  expect(table[0]).toContain('predicted_survived')
  const answer = page.locator('.answer > b')
  await expect(answer).toBeVisible()
  await page.locator('.form').getByLabel('sex').selectOption('female')
  await page.locator('.form').getByLabel('pclass').fill('1')
  await page.locator('.form').getByLabel('adult_male').selectOption('False')
  await expect(answer).toHaveText('1')

  await page.getByRole('tab', { name: 'Trust' }).click()
  await page.locator('.card input[type=file]').setInputFiles({ name: 'same.csv', mimeType: 'text/csv', buffer: readFileSync('../datasets/titanic.csv') })
  await expect(page.getByText('No column changed much.')).toBeVisible()

  await page.getByRole('tab', { name: 'Export' }).click()
  await page.getByRole('button', { name: 'Run the exported code' }).click()
  await expect(page.getByText('They match.')).toBeVisible({ timeout: 60_000 })
  const waiting = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download the zip' }).click()
  const files = Object.keys(unzipSync(readFileSync(await (await waiting).path())))
  expect(files).toEqual(expect.arrayContaining(['train.py', 'notebook.ipynb', 'MODEL_CARD.md', 'service/app.py', 'service/model.joblib']))

  expect(await ask('drop age')).toContain('left out')
  await page.getByRole('button', { name: 'Train', exact: true }).click()
  await page.getByRole('button', { name: 'Stop' }).click()
  await expect(page.locator('.turn.agent').last()).toContainText('is loaded', { timeout: 90_000 })
  expect(outside, 'nothing is sent or fetched outside this site').toEqual([])
})

test('a bad file gives a clear message', async ({ page }) => {
  await page.goto('/#lab')
  await page.locator('.toolbar input[type=file]').setInputFiles({ name: 'bad.csv', mimeType: 'text/csv', buffer: Buffer.from('a,b\n1,2\n') })
  await expect(page.getByRole('alert')).toContainText('At least 20 are needed', { timeout: 90_000 })
})

test('phone layout fits', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 760 })
  for (const path of ['/', '/#lab']) {
    await page.goto(path)
    await page.waitForTimeout(600)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360)
  }
})

import AxeBuilder from "@axe-core/playwright";
import {
  expect,
  test,
  type APIRequestContext,
  type Page,
} from "@playwright/test";

import type { EvalRun, EvalRunResponse } from "../lib/api";
import {
  allZeroNotice,
  chartModel,
  chartNotice,
  compareCandidates,
  compareOptions,
  compareTable,
  docBadges,
  evalsHref,
  percent,
  pickK,
  pickRun,
  runBadges,
  runOptionLabel,
  runTables,
  UNREADABLE_KIND,
  type ChartModel,
  type RunDocument,
} from "../lib/evals";
import {
  API_URL,
  evalRunsSkipReason,
  gotoApp,
  isMobileProject,
  primeAppState,
  type ThemeName,
} from "./helpers";

/**
 * The `/evals` page's e2e coverage: the heading, the run picker and the URL
 * that drives it, the picked run's chart (or why it has none) and its
 * tables, the k control, two runs compared (`?compare=`), axe passes over
 * the charted page and the comparison, and the developer entry points (the
 * sidebar's developer row, the ⌘K command) with developer mode on and off.
 *
 * Read-only by construction: the page writes nothing, and a spec never saves
 * a run. The specs that need saved runs read the live list and skip cleanly
 * when it is too short (`evalRunsSkipReason`), and derive what they expect
 * from that same list through `lib/evals.ts`, so no run name is hard-coded.
 */

// The chart's bars and value labels draw at once, rather than after
// Recharts' entry animation.
test.use({ contextOptions: { reducedMotion: "reduce" } });

const THEMES: readonly ThemeName[] = ["light", "dark"];

/** The saved runs, newest first, as the live API lists them. */
async function savedRuns(request: APIRequestContext): Promise<EvalRun[]> {
  const response = await request.get(`${API_URL}/api/evals`);
  expect(response.ok()).toBe(true);
  return (await response.json()) as EvalRun[];
}

/**
 * One saved run as the live API opens it: its row and its file. An `api`
 * container built before the route answers the framework's own 404
 * (`not_found`, not `eval_run_not_found`), and the spec skips naming it.
 */
async function openedRun(
  request: APIRequestContext,
  run: EvalRun,
): Promise<EvalRunResponse> {
  const path = `/api/evals/${encodeURIComponent(run.name)}`;
  const response = await request.get(`${API_URL}${path}`);
  const body = (await response.json()) as {
    error?: { code?: string };
  } & Partial<EvalRunResponse>;
  test.skip(
    response.status() === 404 && body.error?.code === "not_found",
    `GET ${path} → 404: the api container predates the route`,
  );
  expect(response.ok(), `GET ${path} → ${response.status()}`).toBe(true);
  return body as EvalRunResponse;
}

/** The page's heading — present with or without saved runs. */
function heading(page: Page) {
  return page.getByRole("heading", { name: "Evals", level: 1 });
}

/** The run picker: a Base UI select trigger labelled "Run". */
function picker(page: Page) {
  return page.getByRole("combobox", { name: "Run" });
}

/** The "Compare with" select: a Base UI select trigger with that label. */
function comparePicker(page: Page) {
  return page.getByRole("combobox", { name: "Compare with" });
}

/** The chart's card: a region named by its title. */
function chartRegion(page: Page, k: number) {
  return page.getByRole("region", {
    name: `Failed retrievals @${k}`,
    exact: true,
  });
}

/**
 * The newest charted run and its chart at the run's default k, or a skip
 * naming the eval that saves one.
 */
async function chartedRun(
  request: APIRequestContext,
): Promise<{ run: EvalRun; model: ChartModel }> {
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const run = (await savedRuns(request)).find((entry) => entry.chartable);
  test.skip(
    run === undefined,
    "no saved run is charted — run `uv run --group eval main.py eval cookbook` first",
  );
  const { document } = await openedRun(request, run!);
  const k = pickK(document, null);
  test.skip(k === null, `${run!.name} records no k values`);
  return { run: run!, model: chartModel(document, k!) };
}

/**
 * Two charted runs of one kind and their files: the newest charted run that
 * has a candidate, compared with its newest candidate. Skips, naming the
 * eval to run again, when no two charted runs share a kind.
 */
async function comparedRuns(request: APIRequestContext): Promise<{
  runs: EvalRun[];
  run: EvalRun;
  baseline: EvalRun;
  doc: RunDocument;
  baselineDoc: RunDocument;
}> {
  const reason = await evalRunsSkipReason(request, { minimum: 2 });
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);
  const run = runs.find((entry) => compareCandidates(runs, entry).length > 0);
  test.skip(
    run === undefined,
    "no two charted runs share a kind — run `uv run --group eval main.py eval cookbook` twice first",
  );
  const [baseline] = compareCandidates(runs, run!);
  const { document: doc } = await openedRun(request, run!);
  const { document: baselineDoc } = await openedRun(request, baseline);
  return { runs, run: run!, baseline, doc, baselineDoc };
}

/** Assert the header says what `run` is: its picker line and its badges. */
async function expectShowing(page: Page, run: EvalRun): Promise<void> {
  await expect(picker(page)).toHaveText(runOptionLabel(run));
  const about = page.getByRole("list", { name: "About this run" });
  for (const badge of runBadges(run)) {
    await expect(about.getByText(badge, { exact: true })).toBeVisible();
  }
}

test("URL: bare /evals opens the default run, and ?run= picks one", async ({
  page,
  request,
}) => {
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);

  await primeAppState(page);
  await page.goto("/evals");
  await expect(heading(page)).toBeVisible();
  // The newest charted run, else the newest run.
  await expectShowing(page, pickRun(runs, null)!);

  const oldest = runs[runs.length - 1];
  await page.goto(`/evals?run=${encodeURIComponent(oldest.name)}`);
  await expectShowing(page, oldest);
});

test("picking a run rewrites ?run= without a history entry, and a reload keeps it", async ({
  page,
  request,
}) => {
  const reason = await evalRunsSkipReason(request, { minimum: 2 });
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);
  const shown = pickRun(runs, null)!;
  // Another run whose picker line no other run shares, so the click is exact.
  const other = runs.find(
    (run) =>
      run.name !== shown.name &&
      runs.filter((entry) => runOptionLabel(entry) === runOptionLabel(run))
        .length === 1,
  );
  test.skip(other === undefined, "every other run shares its picker line");

  await primeAppState(page);
  await page.goto("/evals");
  await expectShowing(page, shown);
  const entries = await page.evaluate(() => window.history.length);

  await picker(page).click();
  await page
    .getByRole("option", { name: runOptionLabel(other!), exact: true })
    .click();
  await page.waitForURL((url) => url.searchParams.get("run") === other!.name);
  await expectShowing(page, other!);
  expect(await page.evaluate(() => window.history.length)).toBe(entries);

  await page.reload();
  await expectShowing(page, other!);
});

test("an unknown ?run= says so, above the default run", async ({
  page,
  request,
}) => {
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);

  await primeAppState(page);
  await page.goto("/evals?run=nope");
  await expect(
    page.getByRole("status").filter({ hasText: "No saved run is named" }),
  ).toContainText("nope");
  await expectShowing(page, pickRun(runs, null)!);
});

test("a picked run opens as its tables, each under its title", async ({
  page,
  request,
}) => {
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);
  // The default run, and the oldest: on a long-lived stack, a file saved
  // before the strategy table, which opens as one ungrouped table.
  const shown = pickRun(runs, null)!;
  const oldest = runs[runs.length - 1];
  const picks = oldest === shown ? [shown] : [shown, oldest];

  await primeAppState(page);
  for (const run of picks) {
    await page.goto(evalsHref({ run: run.name, compare: null, k: null }));
    await expectShowing(page, run);
    if (run.kind === UNREADABLE_KIND) {
      // Its file can't be opened: a notice stands in for the tables.
      await expect(
        page.getByRole("status").filter({ hasText: "can't be opened" }),
      ).toBeVisible();
      continue;
    }

    const { document } = await openedRun(request, run);
    const tables = page.getByRole("region", { name: "Run tables" });
    for (const table of runTables(document)) {
      if (table.collapsed) {
        // A table the page draws closed (a matrix run's chunker sweep) is a
        // button named by its title until it is opened.
        await tables
          .getByRole("button", { name: table.title, exact: true })
          .click();
      }
      const drawn = tables.getByRole("table", {
        name: table.title,
        exact: true,
      });
      await expect(drawn).toBeVisible();
      // The header row, then every row, headings included (or the one that
      // says nothing was recorded).
      await expect(drawn.getByRole("row")).toHaveCount(
        1 + Math.max(table.rows.length, 1),
      );
    }
    // The badges only the file knows arrive with it, after the run's own.
    const about = page.getByRole("list", { name: "About this run" });
    for (const badge of docBadges(document)) {
      await expect(about.getByText(badge, { exact: true })).toBeVisible();
    }
  }
});

test("every run's tables scroll inside the page, never the window, closed tables opened", async ({
  page,
  request,
}) => {
  // Text for screen readers only (a repeated cell, a closed table's caption)
  // is absolutely positioned: one that escaped the page's scroll area made
  // the window itself scroll, shell and all, on a long table.
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);

  await primeAppState(page);
  for (const run of runs) {
    await page.goto(evalsHref({ run: run.name, compare: null, k: null }));
    await expectShowing(page, run);
    const tables = page.getByRole("region", { name: "Run tables" });
    if (run.kind !== UNREADABLE_KIND) {
      await expect(tables.getByRole("table").first()).toBeAttached();
    }
    for (const closed of await tables
      .getByRole("button", { expanded: false })
      .all()) {
      await closed.click();
    }
    const scrolled = await page.evaluate(() => {
      window.scrollTo(0, document.documentElement.scrollHeight);
      return window.scrollY;
    });
    expect(scrolled, `${run.name} scrolled the window`).toBe(0);
  }
});

test("a charted run draws failed retrievals @k, one facet per index group, above its table", async ({
  page,
  request,
}) => {
  const { run, model } = await chartedRun(request);

  await primeAppState(page);
  await page.goto(evalsHref({ run: run.name, compare: null, k: null }));
  const chart = chartRegion(page, model.k);
  await expect(chart).toBeVisible();

  if (model.allZero) {
    // Every config found every golden chunk: a sentence, not empty bars.
    await expect(chart.getByText(allZeroNotice(model).lead)).toBeVisible();
    await expect(chart.locator(".recharts-surface")).toHaveCount(0);
  } else {
    for (const facet of model.facets) {
      const figure = chart.getByRole("figure", {
        name: facet.label,
        exact: true,
      });
      await expect(figure).toBeVisible();
      // Every config is drawn under its own label, in file order.
      await expect(figure.getByRole("listitem")).toHaveText(
        facet.bars.map((bar) => bar.label),
      );
      // Only the facet's best bar carries its value.
      await expect(figure.locator(".recharts-label-list text")).toHaveText(
        facet.bars.filter((bar) => bar.best).map((bar) => percent(bar.failed)),
      );
    }
    // Two colors need their legend; one doesn't.
    await expect(chart.getByRole("list", { name: "Legend" })).toHaveCount(
      model.others ? 1 : 0,
    );
  }
  // The chart's twin, the table, follows it.
  await expect(page.getByRole("region", { name: "Run tables" })).toBeVisible();
});

test("the k control redraws the chart, rewriting ?k= without a history entry, and a reload keeps it", async ({
  page,
  request,
}) => {
  const { run, model } = await chartedRun(request);
  const other = model.kValues.find((k) => k !== model.k);
  test.skip(other === undefined, `${run.name} has one k value`);

  await primeAppState(page);
  await page.goto(evalsHref({ run: run.name, compare: null, k: null }));
  const control = page.getByRole("radiogroup", { name: "k" });
  const radio = (k: number) =>
    control.getByRole("radio", { name: String(k), exact: true });
  await expect(control.getByRole("radio")).toHaveText(
    model.kValues.map(String),
  );
  await expect(radio(model.k)).toBeChecked();
  await expect(chartRegion(page, model.k)).toBeVisible();
  const entries = await page.evaluate(() => window.history.length);

  await radio(other!).click();
  await page.waitForURL(
    (url) =>
      url.searchParams.get("run") === run.name &&
      url.searchParams.get("k") === String(other),
  );
  await expect(radio(other!)).toBeChecked();
  await expect(chartRegion(page, other!)).toBeVisible();
  expect(await page.evaluate(() => window.history.length)).toBe(entries);

  await page.reload();
  await expect(radio(other!)).toBeChecked();
  await expect(chartRegion(page, other!)).toBeVisible();
});

test("a run without a chart says why above its table, and has no k control", async ({
  page,
  request,
}) => {
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const plain = (await savedRuns(request)).find(
    (run) => !run.chartable && run.kind !== UNREADABLE_KIND,
  );
  test.skip(plain === undefined, "every saved run is charted or unreadable");
  const { document } = await openedRun(request, plain!);
  const notice = chartNotice(plain!, document)!;

  await primeAppState(page);
  await page.goto(evalsHref({ run: plain!.name, compare: null, k: null }));
  await expect(
    page.getByRole("status").filter({ hasText: notice.lead }),
  ).toContainText(notice.body);
  await expect(page.getByRole("region", { name: "Run tables" })).toBeVisible();
  await expect(
    page.getByRole("region", { name: /^Failed retrievals @/ }),
  ).toHaveCount(0);
  await expect(page.getByRole("radiogroup", { name: "k" })).toHaveCount(0);
  // Only charted runs compare.
  await expect(comparePicker(page)).toHaveCount(0);
});

test("?compare= pairs a second run's bars with the picked run's, and the table sets them side by side", async ({
  page,
  request,
}) => {
  const { run, baseline, doc, baselineDoc } = await comparedRuns(request);
  const k = pickK(doc, null);
  test.skip(k === null, `${run.name} records no k values`);
  // The two runs as the page compares them: each as the list has it.
  const compared = { selected: run, baseline, baselineDoc };
  const model = chartModel(doc, k!, compared);

  await primeAppState(page);
  await page.goto(
    evalsHref({ run: run.name, compare: baseline.name, k: null }),
  );
  await expectShowing(page, run);
  await expect(comparePicker(page)).toHaveText(runOptionLabel(baseline));
  const chart = chartRegion(page, model.k);
  await expect(chart).toBeVisible();

  if (model.allZero) {
    await expect(chart.getByText(allZeroNotice(model).lead)).toBeVisible();
  } else {
    // The legend names the two runs, in the order each pair is drawn.
    await expect(
      chart.getByRole("list", { name: "Legend" }).getByRole("listitem"),
    ).toHaveText([model.comparison!.baseline, model.comparison!.selected]);
    for (const facet of model.facets) {
      const figure = chart.getByRole("figure", {
        name: facet.label,
        exact: true,
      });
      await expect(figure).toBeVisible();
      // Every config under its label; one only a run measured says which.
      await expect(figure.getByRole("listitem")).toHaveText(
        facet.bars.map((bar) =>
          bar.status === "new" || bar.status === "dropped"
            ? `${bar.label} ${bar.status}`
            : bar.label,
        ),
      );
      // Two series, the baseline's then the selected run's, each drawing a
      // bar wherever its run has a number.
      const series = figure.locator(".recharts-bar");
      await expect(series).toHaveCount(2);
      await expect(
        series.nth(0).locator(".recharts-bar-rectangle"),
      ).toHaveCount(facet.bars.filter((bar) => bar.baseline != null).length);
      await expect(
        series.nth(1).locator(".recharts-bar-rectangle"),
      ).toHaveCount(facet.bars.filter((bar) => bar.failed !== null).length);
      // The value label stays on the selected run's best bar.
      await expect(figure.locator(".recharts-label-list text")).toHaveText(
        facet.bars.filter((bar) => bar.best).map((bar) => percent(bar.failed)),
      );
    }
  }

  // One table, in place of the run's own: baseline, selected and Δ at k.
  const tables = page.getByRole("region", { name: "Run tables" });
  const table = compareTable(doc, compared, model.k);
  await expect(tables.getByRole("table")).toHaveCount(1);
  const drawn = tables.getByRole("table", { name: table.title, exact: true });
  await expect(drawn).toBeVisible();
  await expect(drawn.getByRole("columnheader")).toHaveText(
    table.columns.map((column) => column.label),
  );
  await expect(drawn.getByRole("row")).toHaveCount(1 + table.rows.length);
});

test("Compare with offers the run's candidates: a pick writes ?compare=, None drops it, neither adds a history entry", async ({
  page,
  request,
}) => {
  const { runs, run, baseline } = await comparedRuns(request);
  const options = compareOptions(run, compareCandidates(runs, run));

  await primeAppState(page);
  await page.goto(evalsHref({ run: run.name, compare: null, k: null }));
  await expectShowing(page, run);
  await expect(comparePicker(page)).toHaveText("None");
  const entries = await page.evaluate(() => window.history.length);

  await comparePicker(page).click();
  await expect(page.getByRole("option")).toHaveText(
    options.map((option) => option.label),
  );
  await page
    .getByRole("option", { name: runOptionLabel(baseline), exact: true })
    .click();
  await page.waitForURL(
    (url) =>
      url.searchParams.get("run") === run.name &&
      url.searchParams.get("compare") === baseline.name,
  );
  await expect(comparePicker(page)).toHaveText(runOptionLabel(baseline));
  await expect(page.getByRole("region", { name: "Run tables" })).toBeVisible();

  await comparePicker(page).click();
  await page.getByRole("option", { name: "None", exact: true }).click();
  await page.waitForURL(
    (url) =>
      url.searchParams.get("run") === run.name &&
      !url.searchParams.has("compare"),
  );
  await expect(comparePicker(page)).toHaveText("None");
  expect(await page.evaluate(() => window.history.length)).toBe(entries);
});

test("picking another run keeps the comparison only while it is a candidate", async ({
  page,
  request,
}) => {
  const { runs, run, baseline } = await comparedRuns(request);
  // Runs whose picker line no other run shares, so each click is exact.
  const unique = (entry: EvalRun) =>
    runs.filter((other) => runOptionLabel(other) === runOptionLabel(entry))
      .length === 1;
  test.skip(!unique(baseline), "the baseline shares its picker line");
  const third = compareCandidates(runs, run).find(
    (entry) => entry.name !== baseline.name && unique(entry),
  );

  await primeAppState(page);
  if (third !== undefined) {
    // Another run of the kind still compares with the same baseline.
    await page.goto(
      evalsHref({ run: run.name, compare: baseline.name, k: null }),
    );
    await expectShowing(page, run);
    await picker(page).click();
    await page
      .getByRole("option", { name: runOptionLabel(third), exact: true })
      .click();
    await page.waitForURL((url) => url.searchParams.get("run") === third.name);
    expect(new URL(page.url()).searchParams.get("compare")).toBe(
      baseline.name,
    );
    await expect(comparePicker(page)).toHaveText(runOptionLabel(baseline));
  }

  // The baseline itself can't be compared with itself: the comparison goes.
  await page.goto(evalsHref({ run: run.name, compare: baseline.name, k: null }));
  await expectShowing(page, run);
  await picker(page).click();
  await page
    .getByRole("option", { name: runOptionLabel(baseline), exact: true })
    .click();
  await page.waitForURL((url) => url.searchParams.get("run") === baseline.name);
  expect(new URL(page.url()).searchParams.has("compare")).toBe(false);
  await expect(comparePicker(page)).toHaveText("None");
});

test("a charted run with no other charted run of its kind has nothing to compare with", async ({
  page,
  request,
}) => {
  const reason = await evalRunsSkipReason(request);
  test.skip(reason !== null, reason ?? "");
  const runs = await savedRuns(request);
  const lone = runs.find(
    (run) => run.chartable && compareCandidates(runs, run).length === 0,
  );
  test.skip(
    lone === undefined,
    "every charted run has another of its kind to compare with",
  );

  await primeAppState(page);
  // A ?compare= naming no candidate is ignored.
  await page.goto(evalsHref({ run: lone!.name, compare: "nope", k: null }));
  await expectShowing(page, lone!);
  await expect(comparePicker(page)).toBeDisabled();
  await expect(comparePicker(page)).toHaveText(
    compareOptions(lone!, [])[0].label,
  );
});

for (const theme of THEMES) {
  test(`axe: the charted page has no critical violations (${theme})`, async ({
    page,
    request,
  }, testInfo) => {
    const { run, model } = await chartedRun(request);

    await primeAppState(page, { theme });
    await page.goto(evalsHref({ run: run.name, compare: null, k: null }));
    await expect(chartRegion(page, model.k)).toBeVisible();
    await expect(
      page.getByRole("region", { name: "Run tables" }),
    ).toBeVisible();

    // Gate on CRITICAL only (the house criterion, as /map's spec does);
    // anything less is attached for the global a11y sweep.
    const results = await new AxeBuilder({ page }).analyze();
    if (results.violations.length > 0) {
      await testInfo.attach(`axe-evals-${theme}-${testInfo.project.name}`, {
        body: JSON.stringify(results.violations, null, 2),
        contentType: "application/json",
      });
    }
    const critical = results.violations.filter(
      (violation) => violation.impact === "critical",
    );
    expect(
      critical,
      `critical axe violations on /evals (${theme}):\n${JSON.stringify(critical, null, 2)}`,
    ).toEqual([]);
  });

  test(`axe: the comparison has no critical violations (${theme})`, async ({
    page,
    request,
  }, testInfo) => {
    const { run, baseline, doc } = await comparedRuns(request);
    const k = pickK(doc, null);
    test.skip(k === null, `${run.name} records no k values`);

    await primeAppState(page, { theme });
    await page.goto(
      evalsHref({ run: run.name, compare: baseline.name, k: null }),
    );
    await expect(chartRegion(page, k!)).toBeVisible();
    await expect(
      page.getByRole("region", { name: "Run tables" }),
    ).toBeVisible();

    const results = await new AxeBuilder({ page }).analyze();
    if (results.violations.length > 0) {
      await testInfo.attach(
        `axe-evals-compare-${theme}-${testInfo.project.name}`,
        {
          body: JSON.stringify(results.violations, null, 2),
          contentType: "application/json",
        },
      );
    }
    const critical = results.violations.filter(
      (violation) => violation.impact === "critical",
    );
    expect(
      critical,
      `critical axe violations on the /evals comparison (${theme}):\n${JSON.stringify(critical, null, 2)}`,
    ).toEqual([]);
  });
}

test("desktop: the developer row's Evals button opens /evals", async ({
  page,
}, testInfo) => {
  test.skip(isMobileProject(testInfo), "the rail is a ≥md surface");
  await primeAppState(page);
  await gotoApp(page);

  // Map and Evals share their own row; Corpus and Graph keep the one above.
  const evals = page.getByRole("button", { name: "Evals", exact: true });
  const row = evals.locator("xpath=..");
  await expect(row.getByRole("button", { name: "Map", exact: true })).toBeVisible();
  await expect(row.getByRole("button", { name: "Corpus" })).toHaveCount(0);

  await evals.click();
  await page.waitForURL(/\/evals(\?|$)/, { timeout: 15_000 });
  await expect(heading(page)).toBeVisible();
});

test("mobile: the nav drawer's Evals entry opens /evals", async ({
  page,
}, testInfo) => {
  test.skip(!isMobileProject(testInfo), "the entry lives in the mobile drawer");
  await primeAppState(page);
  await gotoApp(page);

  await page.getByRole("button", { name: "Open navigation" }).click();
  const drawer = page.locator("[data-slot=drawer-popup]");
  await expect(drawer).toBeVisible();
  await drawer.getByRole("button", { name: "Evals", exact: true }).click();

  await page.waitForURL(/\/evals(\?|$)/, { timeout: 15_000 });
  await expect(heading(page)).toBeVisible();
});

test("palette: the Eval results command opens /evals", async ({ page }) => {
  await primeAppState(page);
  await gotoApp(page);

  await page.keyboard.press("ControlOrMeta+k");
  const palette = page.locator("[data-slot=command-palette]");
  await expect(palette).toBeVisible();

  await page.getByLabel("Type a command or search").fill("recall");
  const command = palette.getByRole("option", {
    name: "Eval results",
    exact: true,
  });
  await expect(command).toBeVisible();
  await command.click();

  await page.waitForURL(/\/evals(\?|$)/, { timeout: 15_000 });
  await expect(heading(page)).toBeVisible();
});

test("developer mode off hides the row and the palette entry, but /evals still loads", async ({
  page,
}, testInfo) => {
  await primeAppState(page, { developerMode: false });
  await gotoApp(page);

  // On a phone the row would live in the navigation drawer, so look there.
  const mobile = isMobileProject(testInfo);
  if (mobile) {
    await page.getByRole("button", { name: "Open navigation" }).click();
    await expect(page.locator("[data-slot=drawer-popup]")).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Corpus", exact: true }),
    ).toBeVisible();
  }
  for (const name of ["Map", "Evals"]) {
    await expect(page.getByRole("button", { name, exact: true })).toHaveCount(0);
  }
  if (mobile) await page.keyboard.press("Escape");

  // Searched for, not just looked for: a leftover in Base UI's item registry
  // would still surface here.
  await page.keyboard.press("ControlOrMeta+k");
  const palette = page.locator("[data-slot=command-palette]");
  await expect(palette).toBeVisible();
  await page.getByLabel("Type a command or search").fill("eval");
  await expect(
    palette.getByRole("option", { name: "Eval results", exact: true }),
  ).toHaveCount(0);
  await page.keyboard.press("Escape");

  // A cosmetic gate only: the route stays reachable by URL.
  await page.goto("/evals");
  await expect(heading(page)).toBeVisible();
});

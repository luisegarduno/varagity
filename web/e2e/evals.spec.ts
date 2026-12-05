import {
  expect,
  test,
  type APIRequestContext,
  type Page,
} from "@playwright/test";

import type { EvalRun, EvalRunResponse } from "../lib/api";
import {
  docBadges,
  evalsHref,
  pickRun,
  runBadges,
  runOptionLabel,
  runTables,
  UNREADABLE_KIND,
} from "../lib/evals";
import {
  API_URL,
  evalRunsSkipReason,
  gotoApp,
  isMobileProject,
  primeAppState,
} from "./helpers";

/**
 * The `/evals` page's e2e coverage: the heading, the run picker and the URL
 * that drives it, the picked run's tables, and the developer entry points
 * (the sidebar's developer row, the ⌘K command) with developer mode on and
 * off.
 *
 * Read-only by construction: the page writes nothing, and a spec never saves
 * a run. The specs that need saved runs read the live list and skip cleanly
 * when it is too short (`evalRunsSkipReason`), and derive what they expect
 * from that same list through `lib/evals.ts`, so no run name is hard-coded.
 */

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
    await page.goto(evalsHref({ run: run.name }));
    await expectShowing(page, run);
    if (run.kind === UNREADABLE_KIND) {
      // Its file is not a JSON object: a notice stands in for the tables.
      await expect(
        page.getByRole("status").filter({ hasText: "can't be opened" }),
      ).toBeVisible();
      continue;
    }

    const { document } = await openedRun(request, run);
    const tables = page.getByRole("region", { name: "Run tables" });
    for (const table of runTables(document)) {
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

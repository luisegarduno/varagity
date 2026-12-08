"use client";

import { useQuery } from "@tanstack/react-query";
import { ChartColumnIcon, CircleAlertIcon } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Fragment } from "react";

import { FailedRetrievalsChart } from "@/components/evals/FailedRetrievalsChart";
import { RunControls } from "@/components/evals/RunControls";
import { RunTables } from "@/components/evals/RunTables";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, type EvalRun } from "@/lib/api";
import {
  chartModel,
  chartNotice,
  compareCandidates,
  compareNote,
  comparisonTables,
  docBadges,
  evalsHref,
  keptCompare,
  pickCompare,
  pickK,
  pickRun,
  readEvalsParams,
  runTables,
  UNREADABLE_KIND,
  type ChartModel,
  type ComparedRuns,
  type EvalsParams,
  type RunDocument,
} from "@/lib/evals";
import { evalRunQuery, evalRunsQuery } from "@/lib/queries";

/** The command that saves a run the page can chart. */
const EVAL_COMMAND = "uv run --group eval main.py eval cookbook";

/**
 * The command that starts the optional Phoenix viewer: named, so compose
 * starts nothing else, and waited on, so it returns once Phoenix answers.
 */
const PHOENIX_COMMAND = "docker compose --profile phoenix up -d --wait phoenix";

/** The API's code for a run whose file is not a JSON object it can send (`422`). */
const UNREADABLE_CODE = "eval_run_unreadable";

/**
 * The `/evals` page: the saved eval runs, with the one the URL picks open
 * as its failed-retrievals chart (when the API calls it `chartable`) above
 * its tables, or, given a run to compare it with, the two runs side by
 * side.
 *
 * Holds no state of its own. `?run=`, `?compare=` and `?k=` are read with
 * `useSearchParams` (hence the page's Suspense boundary), the run list
 * comes from `evalRunsQuery` and the runs' files from `evalRunQuery`, and
 * everything else is derived from those on every render. Picking another
 * run, comparison or k rewrites the URL with `router.replace`, which adds
 * no history entry, and a reload or a copied link opens the same view. A
 * run the page doesn't chart says why above its tables; a charted one ends
 * with the line that names its per-question drill-down in Phoenix.
 */
export function EvalsView() {
  const router = useRouter();
  const params = readEvalsParams(useSearchParams());
  const { data: runs, error } = useQuery(evalRunsQuery());
  const run = runs === undefined ? null : pickRun(runs, params.run);
  const missing =
    run !== null && params.run !== null && run.name !== params.run;
  // What the run can be compared with (charted runs of its kind), and the
  // one ?compare= picks among them; any other ?compare= is ignored.
  const candidates =
    runs === undefined || run === null ? [] : compareCandidates(runs, run);
  const baseline =
    runs === undefined || run === null
      ? null
      : pickCompare(runs, run, params.compare);
  // The picked run's file: not asked for while no run is picked, nor for a
  // run the list already calls unreadable, which could only answer 422.
  const detail = useQuery({
    ...evalRunQuery(run?.name ?? ""),
    enabled: run !== null && run.kind !== UNREADABLE_KIND,
  });
  // The baseline's file, asked for beside the run's rather than after it.
  const baselineDetail = useQuery({
    ...evalRunQuery(baseline?.name ?? ""),
    enabled: baseline !== null,
  });
  const doc = detail.data?.document;
  const baselineDoc =
    baseline === null ? undefined : baselineDetail.data?.document;
  // The two runs compared, once the baseline's file is in, each as the list
  // has it: the chart and the table name them by the times their badges
  // and the picker show.
  const compared: ComparedRuns | undefined =
    run === null || baseline === null || baselineDoc === undefined
      ? undefined
      : { selected: run, baseline, baselineDoc };
  // What the run shows above its tables: the notice that says why it has no
  // chart, else its chart at the URL's k when the run has it (else at its
  // largest), alone or beside the baseline's once that file is in.
  const notice =
    run !== null && doc !== undefined ? chartNotice(run, doc) : null;
  const k = doc !== undefined && notice === null ? pickK(doc, params.k) : null;
  const chart =
    doc !== undefined && k !== null ? chartModel(doc, k, compared) : null;
  // The page's next URL, written without a history entry.
  const go = (next: EvalsParams) =>
    router.replace(evalsHref(next), { scroll: false });

  let body: React.ReactNode;
  if (runs === undefined) {
    body =
      error === null ? (
        <RunSkeleton />
      ) : (
        <LoadError title="Could not list the saved runs." error={error} />
      );
  } else if (run === null) {
    body = <NoRuns />;
  } else {
    let tables: React.ReactNode;
    if (run.kind === UNREADABLE_KIND) {
      tables = <Unreadable run={run} />;
    } else if (doc === undefined) {
      if (detail.error === null) {
        tables = (
          <>
            {run.chartable && <ChartSkeleton />}
            <TablesSkeleton />
          </>
        );
      } else {
        tables =
          detail.error instanceof ApiError &&
          detail.error.code === UNREADABLE_CODE ? (
            <Unreadable run={run} />
          ) : (
            <LoadError title="Could not open this run." error={detail.error} />
          );
      }
    } else if (chart === null) {
      tables = (
        <>
          {notice !== null && (
            <Notice>
              <span className="font-medium">{notice.lead}</span> {notice.body}
            </Notice>
          )}
          <RunTables run={run.name} baseline={null} tables={runTables(doc)} />
        </>
      );
    } else if (baseline === null) {
      tables = (
        <>
          <FailedRetrievalsChart model={chart} />
          <RunTables run={run.name} baseline={null} tables={runTables(doc)} />
        </>
      );
    } else {
      tables = (
        <Comparison
          run={run.name}
          baseline={baseline.name}
          note={compareNote(run, baseline)}
          doc={doc}
          chart={chart}
          compared={compared}
          baselineError={baselineDetail.error}
        />
      );
    }
    body = (
      <>
        {missing && (
          <Notice>
            No saved run is named{" "}
            <code className="font-mono text-xs">{params.run}</code>. Showing
            the default run instead.
          </Notice>
        )}
        <RunControls
          runs={runs}
          run={run}
          requested={params}
          details={doc === undefined ? [] : docBadges(doc)}
          // A new run keeps the URL's k, which applies when that run has
          // it, and the comparison while it is still a candidate for it.
          onRun={(name) =>
            go({
              run: name,
              compare: keptCompare(runs, name, baseline?.name ?? null),
              k: params.k,
            })
          }
          candidates={candidates}
          compare={baseline}
          // A new comparison or k pins the run it was picked for.
          onCompare={(name) =>
            go({ run: run.name, compare: name, k: params.k })
          }
          kValues={chart?.kValues ?? []}
          k={chart?.k ?? null}
          onK={(next) =>
            go({ run: run.name, compare: baseline?.name ?? null, k: next })
          }
        />
        {tables}
        {chart !== null && <DrillDown run={run.name} />}
      </>
    );
  }

  return <EvalsShell>{body}</EvalsShell>;
}

/**
 * Two runs side by side: the line that says when they aren't like for
 * like, then, once the baseline's file is in (`compared`), the paired
 * chart (`chart`, drawn with it) and the baseline · selected · Δ table in
 * place of the run's own, followed by what the CLI prints after the run's
 * own table (its lines, a matrix run's chunker sweep). Until then their
 * outlines stand in. A baseline that can't be opened says so, and the
 * selected run shows alone under it.
 */
function Comparison({
  run,
  baseline,
  note,
  doc,
  chart,
  compared,
  baselineError,
}: {
  run: string;
  baseline: string;
  note: string | null;
  doc: RunDocument;
  chart: ChartModel;
  compared: ComparedRuns | undefined;
  baselineError: Error | null;
}) {
  let shown: React.ReactNode;
  if (compared !== undefined) {
    shown = (
      <>
        <FailedRetrievalsChart model={chart} />
        <RunTables
          run={run}
          baseline={baseline}
          tables={comparisonTables(doc, compared, chart.k)}
        />
      </>
    );
  } else if (baselineError !== null) {
    shown = (
      <>
        <LoadError
          title="Could not open the run to compare with."
          error={baselineError}
        />
        <FailedRetrievalsChart model={chart} />
        <RunTables run={run} baseline={baseline} tables={runTables(doc)} />
      </>
    );
  } else {
    shown = (
      <>
        <ChartSkeleton />
        <TablesSkeleton />
      </>
    );
  }
  return (
    <>
      {note !== null && <Notice>{note}</Notice>}
      {shown}
    </>
  );
}

/**
 * The page while the URL is not readable yet (the Suspense fallback): the
 * same shell, so the heading is in the prerendered HTML.
 */
export function EvalsSkeleton() {
  return (
    <EvalsShell>
      <RunSkeleton />
    </EvalsShell>
  );
}

/** The page's frame: the heading and what the page is, then its body. */
function EvalsShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto">
      <header className="border-b border-border px-4 py-5 sm:px-6">
        <h1 className="font-heading text-2xl font-normal">Evals</h1>
        <p className="mt-1 max-w-prose text-sm text-muted-foreground">
          The runs the evals saved in{" "}
          <code className="font-mono text-xs">data/eval/results/</code>, newest
          first. The evals run from the command line; this page only reads
          what they saved.
        </p>
      </header>
      <div className="flex w-full max-w-5xl flex-col gap-4 p-4 sm:p-6">
        {children}
      </div>
    </div>
  );
}

/**
 * Under a charted run, alone or compared: where its per-question view is.
 * The page compares configs, and runs, in aggregate; the optional Phoenix
 * viewer shows each question once `eval phoenix` has imported the run.
 */
function DrillDown({ run }: { run: string }) {
  return (
    <p className="text-xs leading-relaxed text-muted-foreground">
      Per-question drill-down (optional): <Command text={PHOENIX_COMMAND} />{" "}
      then <Command text={`uv run --group eval main.py eval phoenix ${run}`} />{" "}
      → localhost:6006
    </p>
  );
}

/**
 * A shell command set inline, wrapping only between its words: a browser
 * would otherwise break it after a hyphen, splitting `--profile` or a run
 * name (`20261203T224004Z-` / `cookbook`) across lines.
 */
function Command({ text }: { text: string }) {
  return (
    <code className="rounded-md bg-muted px-1.5 py-0.5 font-mono">
      {text.split(" ").map((word, index) => (
        <Fragment key={index}>
          {index > 0 && " "}
          <span className="whitespace-nowrap">{word}</span>
        </Fragment>
      ))}
    </code>
  );
}

/** A one-line aside about what the page is showing, and why. */
function Notice({ children }: { children: React.ReactNode }) {
  return (
    <p
      role="status"
      className="rounded-lg border border-border bg-muted/40 px-4 py-3 text-sm"
    >
      {children}
    </p>
  );
}

/** The picker and the badges, before the run list arrives. */
function RunSkeleton() {
  return (
    <div aria-hidden className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <Skeleton className="h-3 w-8" />
        <Skeleton className="h-8 w-full max-w-sm" />
      </div>
      <div className="flex flex-wrap gap-1.5">
        <Skeleton className="h-6 w-32" />
        <Skeleton className="h-6 w-56" />
        <Skeleton className="h-6 w-24" />
        <Skeleton className="h-6 w-36" />
      </div>
    </div>
  );
}

/** The chart's frame, before a charted run's file arrives. */
function ChartSkeleton() {
  return (
    <div
      aria-hidden
      className="flex flex-col gap-3 rounded-xl p-4 ring-1 ring-foreground/10"
    >
      <Skeleton className="h-4 w-44" />
      <Skeleton className="h-3 w-full max-w-prose" />
      <Skeleton className="mt-2 h-60 w-full" />
    </div>
  );
}

/** A table's outline, before the picked run's file arrives. */
function TablesSkeleton() {
  return (
    <div
      aria-hidden
      className="flex flex-col gap-2 rounded-lg border border-border p-3"
    >
      <Skeleton className="h-4 w-72 max-w-full" />
      {Array.from({ length: 6 }, (_, row) => (
        <Skeleton key={row} className="h-6 w-full" />
      ))}
    </div>
  );
}

/** Nothing saved yet: say where runs come from. */
function NoRuns() {
  return (
    <section
      aria-label="No saved runs"
      className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-border p-8 text-center"
    >
      <span
        aria-hidden
        className="flex size-9 items-center justify-center rounded-full bg-muted"
      >
        <ChartColumnIcon className="size-4 text-muted-foreground" />
      </span>
      <p className="text-sm font-medium">No saved runs yet</p>
      <p className="max-w-prose text-xs leading-relaxed text-muted-foreground">
        Every eval saves its run in{" "}
        <code className="font-mono">data/eval/results/</code> when it finishes.
        Run one from the repo root, and it shows up here:
      </p>
      <code className="rounded-md bg-muted px-2 py-1 font-mono text-xs">
        {EVAL_COMMAND}
      </code>
    </section>
  );
}

/**
 * The picked run's file is not a JSON object the API can send, so there is
 * nothing to tabulate. Such a run still lists, as kind `unreadable` and
 * never charted, so a run caught half-written isn't missing; one the list
 * showed under its own kind lands here only if its file changed since.
 */
function Unreadable({ run }: { run: EvalRun }) {
  return (
    <Notice>
      <span className="font-medium">This run can&apos;t be opened.</span> Its
      file,{" "}
      <code className="font-mono text-xs">
        data/eval/results/{run.name}.json
      </code>
      , is not a JSON object the API can send: a run caught half-written, a
      file damaged by hand, or a run that saved a path that isn&apos;t UTF-8.
      If its eval is still running, reload once it has finished.
    </Notice>
  );
}

/** Something didn't load: say what, in the API's own words when it gave any. */
function LoadError({ title, error }: { title: string; error: Error }) {
  return (
    <div
      role="alert"
      className="flex items-start gap-2.5 rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive"
    >
      <CircleAlertIcon aria-hidden className="mt-0.5 size-4 shrink-0" />
      <p>
        <span className="font-medium">{title}</span>{" "}
        {error instanceof ApiError
          ? error.message
          : "API unreachable — is the stack up? (docker compose up -d)"}
      </p>
    </div>
  );
}

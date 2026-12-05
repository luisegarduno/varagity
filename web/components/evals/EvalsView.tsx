"use client";

import { useQuery } from "@tanstack/react-query";
import { ChartColumnIcon, CircleAlertIcon } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";

import { RunControls } from "@/components/evals/RunControls";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError } from "@/lib/api";
import { evalsHref, pickRun, readEvalsParams } from "@/lib/evals";
import { evalRunsQuery } from "@/lib/queries";

/** The command that saves a run the page can chart. */
const EVAL_COMMAND = "uv run --group eval main.py eval cookbook";

/**
 * The `/evals` page: the saved eval runs, with the one the URL picks.
 *
 * Holds no state of its own. `?run=` is read with `useSearchParams` (hence
 * the page's Suspense boundary), the run list comes from `evalRunsQuery`,
 * and the picked run is derived from both on every render. Picking another
 * run rewrites `?run=` with `router.replace`, which adds no history entry,
 * and a reload or a copied link opens the same run.
 */
export function EvalsView() {
  const router = useRouter();
  const params = readEvalsParams(useSearchParams());
  const { data: runs, error } = useQuery(evalRunsQuery());
  const run = runs === undefined ? null : pickRun(runs, params.run);
  const missing =
    run !== null && params.run !== null && run.name !== params.run;

  let body: React.ReactNode;
  if (runs === undefined) {
    body = error === null ? <RunSkeleton /> : <ListError error={error} />;
  } else if (run === null) {
    body = <NoRuns />;
  } else {
    body = (
      <>
        {missing && (
          <p
            role="status"
            className="rounded-lg border border-border bg-muted/40 px-4 py-3 text-sm"
          >
            No saved run is named{" "}
            <code className="font-mono text-xs">{params.run}</code>. Showing
            the default run instead.
          </p>
        )}
        <RunControls
          runs={runs}
          run={run}
          onRun={(name) =>
            router.replace(evalsHref({ run: name }), { scroll: false })
          }
        />
      </>
    );
  }

  return <EvalsShell>{body}</EvalsShell>;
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

/** The run list didn't load: say why, in the API's own words when it gave any. */
function ListError({ error }: { error: Error }) {
  return (
    <div
      role="alert"
      className="flex items-start gap-2.5 rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive"
    >
      <CircleAlertIcon aria-hidden className="mt-0.5 size-4 shrink-0" />
      <p>
        <span className="font-medium">Could not list the saved runs.</span>{" "}
        {error instanceof ApiError
          ? error.message
          : "API unreachable — is the stack up? (docker compose up -d)"}
      </p>
    </div>
  );
}

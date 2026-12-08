"use client";

import { Radio } from "@base-ui/react/radio";
import { RadioGroup } from "@base-ui/react/radio-group";
import * as React from "react";

import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { EvalRun } from "@/lib/api";
import {
  changesCompare,
  changesRun,
  compareOptions,
  runBadges,
  runOptionLabel,
  type EvalsParams,
} from "@/lib/evals";

/**
 * The picked run's header: the run picker (every saved run, newest first),
 * the run it is compared with, the chart's k for a charted run, and the
 * badges that say what the picked run is.
 *
 * Holds no state. The picked run, the comparison and k come from the URL
 * through the page, and `onRun`, `onCompare` and `onK` are how a pick gets
 * back into the URL, so the controls show what the address bar says, or
 * what the page shows in its place when it names a run the page can't
 * show. A pick is weighed against `requested`, what the URL asks for,
 * rather than against what is shown (`changesRun`, `changesCompare`), so
 * picking the run shown in place of a stale `?run=`, or "None" in place of
 * a `?compare=` the page ignores, rewrites the URL to match the screen.
 * `details` are the badges only the run's file knows (`docBadges`);
 * they arrive with the file, after the run's own, so nothing already shown
 * moves when they do. "Compare with" shows for a run the page charts,
 * offering the `candidates` (`compareCandidates`), and stays, disabled,
 * saying why, when there are none. The k control arrives with the file,
 * after the pickers: it offers the run's own k values (`kValues`, none for
 * a run the page doesn't chart).
 */
export function RunControls({
  runs,
  run,
  requested,
  details,
  onRun,
  candidates,
  compare,
  onCompare,
  kValues,
  k,
  onK,
}: {
  runs: EvalRun[];
  run: EvalRun;
  requested: EvalsParams;
  details: string[];
  onRun: (name: string) => void;
  candidates: EvalRun[];
  compare: EvalRun | null;
  onCompare: (name: string | null) => void;
  kValues: number[];
  k: number | null;
  onK: (k: number) => void;
}) {
  const pickerId = React.useId();
  const compareId = React.useId();
  const kLabelId = React.useId();
  const items = runs.map((entry) => ({
    value: entry.name,
    label: runOptionLabel(entry),
  }));
  const compareItems = compareOptions(run, candidates);
  const current = compare?.name ?? null;
  // runBadges puts the run's kind first; it reads as an identifier.
  const [kind, ...facts] = runBadges(run);

  return (
    <section aria-label="Selected run" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-end gap-x-4 gap-y-3">
        <div className="flex w-full max-w-sm flex-col gap-1">
          <label htmlFor={pickerId} className="text-xs text-muted-foreground">
            Run
          </label>
          <Select
            items={items}
            value={run.name}
            onValueChange={(value) => {
              if (
                typeof value === "string" &&
                changesRun(requested, run, value)
              ) {
                onRun(value);
              }
            }}
          >
            <SelectTrigger
              id={pickerId}
              aria-label="Run"
              className="w-full tabular-nums"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {items.map((item) => (
                <SelectItem
                  key={item.value}
                  value={item.value}
                  className="tabular-nums"
                >
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        {run.chartable && (
          <div className="flex w-full max-w-sm flex-col gap-1">
            <label
              htmlFor={compareId}
              className="text-xs text-muted-foreground"
            >
              Compare with
            </label>
            <Select<string | null>
              items={compareItems}
              value={current}
              disabled={candidates.length === 0}
              onValueChange={(value) => {
                if (changesCompare(requested, value)) onCompare(value);
              }}
            >
              <SelectTrigger
                id={compareId}
                aria-label="Compare with"
                className="w-full tabular-nums"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {compareItems.map((item) => (
                  <SelectItem
                    key={item.value ?? ""}
                    value={item.value}
                    className="tabular-nums"
                  >
                    {item.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}
        {kValues.length > 0 && (
          <div className="flex flex-col gap-1">
            <span id={kLabelId} className="text-xs text-muted-foreground">
              k
            </span>
            {/* A segmented radio group: one tab stop, arrows move between the k values. */}
            <RadioGroup
              aria-labelledby={kLabelId}
              value={k}
              onValueChange={(value) => {
                if (typeof value === "number" && value !== k) onK(value);
              }}
              className="inline-flex h-8 items-stretch gap-0.5 rounded-lg bg-muted p-0.5"
            >
              {kValues.map((value) => (
                <Radio.Root
                  key={value}
                  value={value}
                  className="inline-flex min-w-10 cursor-pointer items-center justify-center rounded-md px-2 text-sm text-muted-foreground tabular-nums transition-colors outline-none select-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 data-checked:bg-card data-checked:font-semibold data-checked:text-foreground data-checked:shadow-xs"
                >
                  {value}
                </Radio.Root>
              ))}
            </RadioGroup>
          </div>
        )}
      </div>
      <ul aria-label="About this run" className="flex flex-wrap gap-1.5">
        <li>
          <Badge size="md" className="font-mono">
            {kind}
          </Badge>
        </li>
        {[...facts, ...details].map((fact, index) => (
          <li key={`${index}:${fact}`}>
            <Badge size="md" variant="outline" className="text-muted-foreground">
              {fact}
            </Badge>
          </li>
        ))}
      </ul>
    </section>
  );
}

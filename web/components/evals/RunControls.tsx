"use client";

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
import { runBadges, runOptionLabel } from "@/lib/evals";

/**
 * The picked run's header: the run picker (every saved run, newest first)
 * and the badges that say what the picked run is.
 *
 * Holds no state. The picked run comes from the URL through the page, and
 * `onRun` is how a pick gets back into the URL, so the picker always shows
 * what the address bar says. `details` are the badges only the run's file
 * knows (`docBadges`); they arrive with the file, after the run's own, so
 * nothing already shown moves when they do.
 */
export function RunControls({
  runs,
  run,
  details,
  onRun,
}: {
  runs: EvalRun[];
  run: EvalRun;
  details: string[];
  onRun: (name: string) => void;
}) {
  const pickerId = React.useId();
  const items = runs.map((entry) => ({
    value: entry.name,
    label: runOptionLabel(entry),
  }));
  // runBadges puts the run's kind first; it reads as an identifier.
  const [kind, ...facts] = runBadges(run);

  return (
    <section aria-label="Selected run" className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <label htmlFor={pickerId} className="text-xs text-muted-foreground">
          Run
        </label>
        <Select
          items={items}
          value={run.name}
          onValueChange={(value) => {
            if (typeof value === "string" && value !== run.name) onRun(value);
          }}
        >
          <SelectTrigger
            id={pickerId}
            aria-label="Run"
            className="w-full max-w-sm tabular-nums"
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

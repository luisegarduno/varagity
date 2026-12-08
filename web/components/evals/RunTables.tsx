import { ChevronRightIcon } from "lucide-react";

import { ScoreTable } from "@/components/evals/ScoreTable";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsiblePanel,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import type { RunTable } from "@/lib/evals";

/**
 * A run's tables in the CLI's order, each with the lines the CLI prints
 * under it. A table that opens collapsed (the chunker sweep) is a button
 * named by its title until it is opened. What the tables hold is
 * `runTables`' call (`lib/evals.ts`); this only lays them out.
 *
 * `run` and `baseline` say whose tables these are: the picked run's name,
 * and the name of the run it is compared with, or `null` when it is shown
 * alone. They are in every table's key, because a collapsed table keeps
 * whether it is open, and a cached run switches in without unmounting
 * these: keyed by title alone, the next run's sweep would open as this
 * one's was left.
 */
export function RunTables({
  run,
  baseline,
  tables,
}: {
  run: string;
  baseline: string | null;
  tables: RunTable[];
}) {
  return (
    <section aria-label="Run tables" className="flex flex-col gap-6">
      {tables.map((table, index) => {
        const key = `${run}:${baseline ?? ""}:${index}:${table.title}`;
        return table.collapsed ? (
          <CollapsedTable key={key} table={table} />
        ) : (
          <div key={key} className="flex flex-col gap-2">
            <ScoreTable table={table} />
            <TableNotes notes={table.notes} />
          </div>
        );
      })}
    </section>
  );
}

/**
 * A table drawn closed, as the mockup's state 5 draws the chunker sweep:
 * its title is the button that opens it, and the table, with the lines
 * under it, sits in the panel. The panel stays in the page while it is
 * closed (`hiddenUntilFound`), so the browser's find in page opens it on a
 * match, as a `<details>` would. Nothing is remembered: its key names the
 * runs it is from (`RunTables`), so another run, or another comparison,
 * opens with it closed again.
 */
function CollapsedTable({ table }: { table: RunTable }) {
  return (
    <Collapsible>
      <CollapsibleTrigger
        render={
          <Button
            variant="ghost"
            className="-ml-2.5 h-auto max-w-full items-start justify-start py-1.5 text-left whitespace-normal"
          />
        }
      >
        <ChevronRightIcon
          aria-hidden
          className="mt-0.5 motion-safe:transition-transform group-aria-expanded/button:rotate-90"
        />
        {table.title}
      </CollapsibleTrigger>
      <CollapsiblePanel hiddenUntilFound>
        <div className="flex flex-col gap-2 pt-2">
          <ScoreTable table={table} captionHidden />
          <TableNotes notes={table.notes} />
        </div>
      </CollapsiblePanel>
    </Collapsible>
  );
}

/** The lines the CLI prints under a table, one paragraph each. */
function TableNotes({ notes }: { notes: string[] }) {
  return notes.map((note, line) => (
    <p
      key={`${line}:${note}`}
      className="px-1 text-xs leading-relaxed text-muted-foreground"
    >
      {note}
    </p>
  ));
}

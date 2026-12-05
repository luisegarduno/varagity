import { ScoreTable } from "@/components/evals/ScoreTable";
import type { RunTable } from "@/lib/evals";

/**
 * A run's tables in the CLI's order, each with the lines the CLI prints
 * under it. What the tables hold is `runTables`' call (`lib/evals.ts`);
 * this only lays them out.
 */
export function RunTables({ tables }: { tables: RunTable[] }) {
  return (
    <section aria-label="Run tables" className="flex flex-col gap-6">
      {tables.map((table, index) => (
        <div key={`${index}:${table.title}`} className="flex flex-col gap-2">
          <ScoreTable table={table} />
          {table.notes.map((note, line) => (
            <p
              key={`${line}:${note}`}
              className="px-1 text-xs leading-relaxed text-muted-foreground"
            >
              {note}
            </p>
          ))}
        </div>
      ))}
    </section>
  );
}

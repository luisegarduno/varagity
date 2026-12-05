import { tableSections, type RunTable } from "@/lib/evals";
import { cn } from "@/lib/utils";

/**
 * One run table (`lib/evals.ts` builds it), drawn as a plain semantic
 * table in the corpus tables' look: the title is its caption, the column
 * headers and each row's first cell are header cells, and numbers sit
 * right-aligned in tabular figures.
 *
 * Each index group is its own `<tbody>` whose heading is a `rowgroup`
 * header, so assistive tech hears "contextual index" with a row, and the
 * two groups' identically named configs ("semantic" in both) stay apart.
 * Rows and columns the CLI prints dim are muted here.
 */
export function ScoreTable({ table }: { table: RunTable }) {
  const span = table.columns.length;
  const sections = tableSections(table.rows);

  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full text-left text-sm">
        <caption className="border-b border-border px-3 py-2 text-left text-sm font-medium">
          {table.title}
        </caption>
        <thead className="bg-muted/40 text-xs text-muted-foreground">
          <tr>
            {table.columns.map((column, index) => (
              <th
                key={`${index}:${column.label}`}
                scope="col"
                className={cn(
                  "whitespace-nowrap px-3 py-2 font-medium",
                  column.numeric && "text-right",
                )}
              >
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        {sections.length === 0 ? (
          <tbody>
            <tr className="border-t border-border">
              <td colSpan={span} className="px-3 py-2 text-muted-foreground">
                Nothing recorded.
              </td>
            </tr>
          </tbody>
        ) : (
          sections.map((rows, section) => (
            <tbody key={section}>
              {rows.map((row, index) =>
                row.heading ? (
                  <tr
                    key={index}
                    className="border-t border-border bg-muted/25"
                  >
                    <th
                      scope="rowgroup"
                      colSpan={span}
                      className="px-3 py-1.5 text-xs font-semibold text-foreground"
                    >
                      {row.cells[0]}
                    </th>
                  </tr>
                ) : (
                  <tr
                    key={index}
                    className={cn(
                      "border-t border-border transition-colors hover:bg-muted/30",
                      row.dim && "text-muted-foreground",
                    )}
                  >
                    {table.columns.map((column, cell) =>
                      cell === 0 ? (
                        <th
                          key={cell}
                          scope="row"
                          className={cn(
                            "px-3 py-2 font-normal",
                            row.indent && "pl-7",
                          )}
                        >
                          {row.cells[cell]}
                        </th>
                      ) : (
                        <td
                          key={cell}
                          className={cn(
                            "px-3 py-2",
                            column.numeric &&
                              "whitespace-nowrap text-right font-mono text-xs tabular-nums",
                            column.dim && "text-muted-foreground",
                          )}
                        >
                          {row.cells[cell]}
                        </td>
                      ),
                    )}
                  </tr>
                ),
              )}
            </tbody>
          ))
        )}
      </table>
    </div>
  );
}

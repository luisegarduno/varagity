"use client";

import { Fragment, useId, useSyncExternalStore } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  XAxis,
  YAxis,
} from "recharts";

import { Card, CardContent, CardHeader } from "@/components/ui/card";
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import {
  allZeroNotice,
  axisTick,
  barSummary,
  chartSubtitle,
  fixed,
  percent,
  type ChartBar,
  type ChartComparison,
  type ChartFacet,
  type ChartModel,
} from "@/lib/evals";
import { cn } from "@/lib/utils";

/**
 * The chart's series, by what a bar is. One run alone is colored by
 * membership in the six, and a comparison by run: the baseline a lighter
 * step of the accent (a darker one in dark mode), the selected run the
 * accent itself. The colors are
 * design tokens derived from the accent per mode (`--chart-1..3` in
 * `globals.css`), so the chart follows the appearance settings; the
 * container scopes them to the chart as `--color-six`, `--color-other`,
 * `--color-baseline` and `--color-selected`, which is what the bars' fills
 * name.
 */
const SERIES = {
  six: { label: "In Anthropic's six", color: "var(--chart-1)" },
  other: { label: "Other strategies", color: "var(--chart-3)" },
  baseline: { label: "Baseline run", color: "var(--chart-2)" },
  selected: { label: "Selected run", color: "var(--chart-1)" },
} satisfies ChartConfig;

/** The baseline run's bars, as the container scopes `SERIES.baseline`. */
const BASELINE_FILL = "var(--color-baseline)";

/** The selected run's bars in a comparison, as the container scopes `SERIES.selected`. */
const SELECTED_FILL = "var(--color-selected)";

/** The value axis' width in px: its ticks' column, left of the first facet's plot. */
const AXIS_WIDTH = 38;

/** The plot's margin: room above for the top tick and a value label, and below for the 0% tick. */
const PLOT_MARGIN = { top: 16, right: 0, bottom: 8, left: 0 };

/** A bar at 0.0% keeps a 2px stub, so it reads as zero rather than as a config with no number (which draws nothing). */
function stub(value: unknown): number {
  return value === 0 ? 2 : 0;
}

// Tailwind's lg: from here the facets sit side by side and share the first
// one's axis; below it they stack, each with its own.
const WIDE_QUERY = "(min-width: 1024px)";

function subscribeWide(onChange: () => void): () => void {
  const mql = window.matchMedia(WIDE_QUERY);
  mql.addEventListener("change", onChange);
  return () => mql.removeEventListener("change", onChange);
}

function isWideSnapshot(): boolean {
  return window.matchMedia(WIDE_QUERY).matches;
}

function isWideServerSnapshot(): boolean {
  // Never prerendered in practice: the chart waits for the run's file.
  return true;
}

/**
 * Failed retrievals @k for one run, one facet per index group it names:
 * every config is a bar, the six in the accent and the rest in grey, and
 * each facet's best bar carries its value. Given a comparison, each config
 * is a pair instead, the baseline run's bar beside the selected run's, and
 * a config only one run measured is a single bar marked "new" or
 * "dropped". `lib/evals.ts` (`chartModel`) decides everything drawn here;
 * this only lays it out.
 *
 * The facets share one value axis, so bars compare across them. Side by
 * side, each facet is as wide as its bar count and only the first draws
 * the axis; stacked (below `lg`), each draws its own. Every bar's numbers
 * are in its tooltip, on hover and from the keyboard (Tab into a facet,
 * then the arrow keys), and in the table under the chart, which is its
 * twin.
 */
export function FailedRetrievalsChart({ model }: { model: ChartModel }) {
  const titleId = useId();
  const wide = useSyncExternalStore(
    subscribeWide,
    isWideSnapshot,
    isWideServerSnapshot,
  );
  const { comparison } = model;

  return (
    <Card role="region" aria-labelledby={titleId}>
      <CardHeader className="flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
        <div className="flex max-w-prose min-w-0 flex-col gap-1">
          <h2 id={titleId} className="text-sm font-semibold">
            Failed retrievals @{model.k}
          </h2>
          <p className="text-xs leading-relaxed text-muted-foreground">
            {chartSubtitle(model)}
          </p>
        </div>
        {!model.allZero &&
          (comparison !== null ? (
            <Legend
              entries={[
                { swatch: "bg-chart-2", label: comparison.baseline },
                { swatch: "bg-chart-1", label: comparison.selected },
              ]}
            />
          ) : (
            model.others && (
              <Legend
                entries={[
                  { swatch: "bg-chart-1", label: SERIES.six.label },
                  { swatch: "bg-chart-3", label: SERIES.other.label },
                ]}
              />
            )
          ))}
      </CardHeader>
      <CardContent>
        {model.allZero ? (
          <AllZero model={model} />
        ) : (
          <div className="flex flex-col lg:flex-row">
            {model.facets.map((facet, index) => (
              <Fragment key={facet.key}>
                {index > 0 && (
                  <div
                    aria-hidden
                    className="my-5 h-px shrink-0 bg-border lg:mx-3.5 lg:mt-4 lg:mb-0 lg:h-auto lg:w-px"
                  />
                )}
                <Facet
                  facet={facet}
                  model={model}
                  axis={!wide || index === 0}
                  wide={wide}
                />
              </Fragment>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/**
 * The chart's series, keyed as the bars are drawn: a swatch, then the
 * name. One run's are the six and the others; a comparison's, its runs.
 */
function Legend({
  entries,
}: {
  entries: { swatch: string; label: string }[];
}) {
  return (
    <ul
      aria-label="Legend"
      className="flex flex-wrap gap-x-3.5 gap-y-1.5 text-xs text-muted-foreground"
    >
      {entries.map((entry) => (
        <li key={entry.label} className="inline-flex items-center gap-1.5">
          <span
            aria-hidden
            className={cn("size-2.5 rounded-[3px]", entry.swatch)}
          />
          {entry.label}
        </li>
      ))}
    </ul>
  );
}

/** Every config failed 0.0%: a row of empty bars would say less than a sentence. */
function AllZero({ model }: { model: ChartModel }) {
  const { lead, body } = allZeroNotice(model);
  return (
    <div className="grid justify-items-start gap-1.5 rounded-xl border border-dashed border-border px-5 py-5 text-sm text-muted-foreground">
      <p className="font-semibold text-foreground">{lead}</p>
      <p className="max-w-prose">{body}</p>
    </div>
  );
}

/**
 * One index group: its bars on the shared axis, the configs' labels under
 * them, and the group's name as the caption.
 *
 * The labels are HTML rather than axis ticks, so a long one wraps instead
 * of being dropped, and each sits under its bar (or pair): the plot and
 * the label row start at the same inset (the axis' width, when this facet
 * draws it) and split the rest into equal slots, as the chart's band scale
 * does. In a comparison, a config one run lacks says which under its label.
 */
function Facet({
  facet,
  model,
  axis,
  wide,
}: {
  facet: ChartFacet;
  model: ChartModel;
  axis: boolean;
  wide: boolean;
}) {
  const { comparison } = model;
  const inset = { paddingLeft: axis ? AXIS_WIDTH : 0 };
  // Side by side, a facet grows with its bar count, so every bar's slot is
  // the same width whichever facet it is in.
  const size = wide
    ? { flex: `${facet.bars.length} 1 ${axis ? AXIS_WIDTH : 0}px` }
    : undefined;

  return (
    <figure className="flex min-w-0 flex-col" style={size}>
      <ChartContainer
        config={SERIES}
        className="aspect-auto h-60 w-full rounded-md has-[.recharts-surface:focus-visible]:ring-3 has-[.recharts-surface:focus-visible]:ring-ring/50"
      >
        <BarChart
          data={facet.bars}
          accessibilityLayer
          margin={PLOT_MARGIN}
          barGap={comparison === null ? undefined : 2}
          title={`${facet.label}: failed retrievals @${model.k}`}
          desc={facet.bars
            .map(barSummary)
            .join(comparison === null ? ", " : "; ")}
        >
          <CartesianGrid vertical={false} />
          <XAxis dataKey="key" hide />
          <YAxis
            hide={!axis}
            width={AXIS_WIDTH}
            domain={[0, model.max]}
            ticks={model.ticks}
            // Every tick: they are already spaced, and the default would
            // drop 0%, whose label overhangs the plot's bottom edge.
            interval={0}
            tickFormatter={axisTick}
            tickLine={false}
            axisLine={false}
            className="tabular-nums"
          />
          <ChartTooltip
            filterNull={false}
            // Recharts pins a tooltip wider than the plot to the plot's
            // left edge, right of the axis, and on a phone a long label
            // makes one as wide as the chart. Stacked, that runs the axis'
            // width past the chart, where the card cuts off its values, so
            // there it is capped at the plot's width and its lines wrap.
            // Side by side, a tooltip running past the first facet lands
            // on the next one, inside the card, and keeps its width.
            wrapperStyle={{
              zIndex: 10,
              maxWidth: wide ? undefined : `calc(100% - ${AXIS_WIDTH}px)`,
            }}
            content={
              <ChartTooltipContent
                className="min-w-48"
                labelFormatter={(_, payload) => {
                  const bar = payload[0]?.payload as ChartBar | undefined;
                  return bar === undefined
                    ? null
                    : `${bar.label} · ${facet.label}`;
                }}
                formatter={(_value, _name, item) => (
                  <BarDetails
                    bar={item.payload as ChartBar}
                    k={model.k}
                    comparison={comparison}
                  />
                )}
              />
            }
          />
          {/* The baseline's bar, left of the selected run's. Its tooltip
              entry is hidden: the selected bar's entry tells the pair. */}
          {comparison !== null && (
            <Bar
              dataKey="baseline"
              fill={BASELINE_FILL}
              tooltipType="none"
              radius={[3, 3, 0, 0]}
              maxBarSize={16}
              minPointSize={stub}
            />
          )}
          <Bar
            dataKey="failed"
            // Alone, each bar's own `fill` (its row's) colors it; compared,
            // the rows carry none and this colors every selected bar.
            fill={comparison === null ? SERIES.six.color : SELECTED_FILL}
            radius={comparison === null ? [4, 4, 0, 0] : [3, 3, 0, 0]}
            maxBarSize={comparison === null ? 24 : 16}
            minPointSize={stub}
          >
            <LabelList
              dataKey={(bar: ChartBar) =>
                bar.best ? percent(bar.failed) : null
              }
              position="top"
              className="fill-foreground font-semibold tabular-nums"
            />
          </Bar>
        </BarChart>
      </ChartContainer>
      <ul className="flex pb-2" style={inset}>
        {facet.bars.map((bar) => (
          <li
            key={bar.key}
            className={cn(
              "min-w-0 flex-1 px-0.5 pt-1.5 text-center text-[0.7rem] leading-tight wrap-break-word",
              bar.six ? "text-foreground" : "text-muted-foreground",
            )}
          >
            {bar.label}
            {(bar.status === "new" || bar.status === "dropped") && (
              <>
                {" "}
                <span className="block pt-0.5 text-[0.65rem] text-muted-foreground italic">
                  {bar.status}
                </span>
              </>
            )}
          </li>
        ))}
      </ul>
      {/* Pushed down, so side-by-side captions line up when one facet's labels wrap deeper. */}
      <figcaption
        className="mt-auto border-t border-border pt-2 text-center text-xs font-semibold"
        style={inset}
      >
        {facet.label}
      </figcaption>
    </figure>
  );
}

/**
 * A bar's tooltip rows. Alone: its failed share (keyed with a stroke of its
 * color), then the scores and time the table prints for it. Compared: each
 * run's failed share, keyed with its run's color, then the selected run's
 * recall, and a line for a config one run lacks. The value leads; the label
 * beside it is muted, and wraps when the tooltip is narrow (a phone's), so
 * the value stays whole.
 */
function BarDetails({
  bar,
  k,
  comparison,
}: {
  bar: ChartBar;
  k: number;
  comparison: ChartComparison | null;
}) {
  const rows: { label: string; value: string; key?: string }[] =
    comparison === null
      ? [
          { label: `Failed @${k}`, value: percent(bar.failed), key: bar.fill },
          { label: `recall@${k}`, value: fixed(bar.recall) },
          { label: `pass@${k}`, value: fixed(bar.pass) },
          { label: "s/question", value: fixed(bar.perQuestion, 2) },
        ]
      : [
          {
            label: comparison.baseline,
            value: percent(bar.baseline ?? null),
            key: BASELINE_FILL,
          },
          {
            label: comparison.selected,
            value: percent(bar.failed),
            key: SELECTED_FILL,
          },
          { label: `recall@${k}`, value: fixed(bar.recall) },
        ];
  const notes = [
    bar.status === "new" && "Not in the baseline run",
    bar.status === "dropped" && "Not in the selected run",
    !bar.six && "Outside Anthropic's six",
  ].filter((note) => note !== false);

  return (
    <div className="grid w-full gap-1">
      {rows.map((row) => (
        <div
          key={row.label}
          className="flex items-center justify-between gap-4 leading-none"
        >
          <span className="inline-flex items-center gap-1.5 text-muted-foreground">
            {row.key !== undefined && (
              <span
                aria-hidden
                className="h-0.5 w-3 shrink-0 rounded-full"
                style={{ backgroundColor: row.key }}
              />
            )}
            {row.label}
          </span>
          <span className="shrink-0 font-mono font-medium text-foreground tabular-nums">
            {row.value}
          </span>
        </div>
      ))}
      {notes.map((note) => (
        <p key={note} className="mt-0.5 text-muted-foreground">
          {note}
        </p>
      ))}
    </div>
  );
}

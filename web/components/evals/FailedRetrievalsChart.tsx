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
  chartSubtitle,
  fixed,
  percent,
  type ChartBar,
  type ChartFacet,
  type ChartModel,
} from "@/lib/evals";
import { cn } from "@/lib/utils";

/**
 * The chart's two series, by what a bar is. The colors are design tokens
 * derived from the accent per mode (`--chart-1`, `--chart-3` in
 * `globals.css`), so the chart follows the appearance settings; the
 * container scopes them to the chart as `--color-six` and `--color-other`,
 * which is what each bar's `fill` names.
 */
const SERIES = {
  six: { label: "In Anthropic's six", color: "var(--chart-1)" },
  other: { label: "Other strategies", color: "var(--chart-3)" },
} satisfies ChartConfig;

/** The value axis' width in px: its ticks' column, left of the first facet's plot. */
const AXIS_WIDTH = 38;

/** The plot's margin: room above for the top tick and a value label, and below for the 0% tick. */
const PLOT_MARGIN = { top: 16, right: 0, bottom: 8, left: 0 };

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
 * each facet's best bar carries its value. `lib/evals.ts` (`chartModel`)
 * decides everything drawn here; this only lays it out.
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
        {model.others && !model.allZero && <Legend />}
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

/** The two series, keyed as the bars are drawn: a swatch, then the name. */
function Legend() {
  return (
    <ul
      aria-label="Legend"
      className="flex flex-wrap gap-x-3.5 gap-y-1.5 text-xs text-muted-foreground"
    >
      <li className="inline-flex items-center gap-1.5">
        <span aria-hidden className="size-2.5 rounded-[3px] bg-chart-1" />
        {SERIES.six.label}
      </li>
      <li className="inline-flex items-center gap-1.5">
        <span aria-hidden className="size-2.5 rounded-[3px] bg-chart-3" />
        {SERIES.other.label}
      </li>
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
 * of being dropped, and each sits under its bar: the plot and the label
 * row start at the same inset (the axis' width, when this facet draws it)
 * and split the rest into equal slots, as the chart's band scale does.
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
          title={`${facet.label}: failed retrievals @${model.k}`}
          desc={facet.bars
            .map((bar) => `${bar.label} ${percent(bar.failed)}`)
            .join(", ")}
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
            wrapperStyle={{ zIndex: 10 }}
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
                  <BarDetails bar={item.payload as ChartBar} k={model.k} />
                )}
              />
            }
          />
          <Bar
            dataKey="failed"
            fill={SERIES.six.color}
            radius={[4, 4, 0, 0]}
            maxBarSize={24}
            // A bar at 0.0% keeps a 2px stub, so it reads as zero rather
            // than as a config with no number (which draws nothing).
            minPointSize={(value) => (value === 0 ? 2 : 0)}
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
 * A bar's tooltip rows: its failed share (keyed with a stroke of its
 * color), then the scores and time the table prints for it. The value
 * leads; the label beside it is muted.
 */
function BarDetails({ bar, k }: { bar: ChartBar; k: number }) {
  const rows = [
    { label: `Failed @${k}`, value: percent(bar.failed), keyed: true },
    { label: `recall@${k}`, value: fixed(bar.recall), keyed: false },
    { label: `pass@${k}`, value: fixed(bar.pass), keyed: false },
    { label: "s/question", value: fixed(bar.perQuestion, 2), keyed: false },
  ];
  return (
    <div className="grid w-full gap-1">
      {rows.map((row) => (
        <div
          key={row.label}
          className="flex items-center justify-between gap-4 leading-none"
        >
          <span className="inline-flex items-center gap-1.5 text-muted-foreground">
            {row.keyed && (
              <span
                aria-hidden
                className="h-0.5 w-3 shrink-0 rounded-full"
                style={{ backgroundColor: bar.fill }}
              />
            )}
            {row.label}
          </span>
          <span className="font-mono font-medium text-foreground tabular-nums">
            {row.value}
          </span>
        </div>
      ))}
      {!bar.six && (
        <p className="mt-0.5 text-muted-foreground">
          Outside Anthropic&apos;s six
        </p>
      )}
    </div>
  );
}

import type { Metadata } from "next";
import { Suspense } from "react";

import { EvalsSkeleton, EvalsView } from "@/components/evals/EvalsView";

export const metadata: Metadata = {
  title: "Evals · Varagity",
  description:
    "The saved eval runs — how each retrieval strategy scored, run by run.",
};

/**
 * `/evals` — the saved eval runs, with the one `?run=` picks.
 *
 * A Server Component so the route keeps its metadata. The view reads its
 * state from the URL with `useSearchParams`, which on a prerendered route
 * needs a Suspense boundary (without one, `next build` fails); the
 * fallback draws the same page shell, so the heading is prerendered.
 */
export default function EvalsPage() {
  return (
    <Suspense fallback={<EvalsSkeleton />}>
      <EvalsView />
    </Suspense>
  );
}

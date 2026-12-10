import path from "node:path";

import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname) },
  },
  test: {
    environment: "node",
    include: ["lib/**/*.test.ts", "components/**/*.test.ts"],
    // Coverage floor for the unit-testable pure-logic layer: lib/ only —
    // components are exercised by the opt-in Playwright harness against the
    // live stack, not by Vitest. lib/types.ts is generated (bun run
    // gen:types) and lib/__tests__/ is the suite itself. The thresholds are
    // floors under the measured totals.
    coverage: {
      provider: "v8",
      include: ["lib/**/*.ts"],
      exclude: ["lib/types.ts", "lib/__tests__/**"],
      thresholds: {
        statements: 60,
        branches: 70,
        functions: 50,
        lines: 60,
      },
    },
  },
});

/**
 * The palette seam: window-event buses connecting the ⌘K command palette to
 * the components that own the UI state it drives — the settings drawer, the
 * evidence rail, the composer. The palette fires `notify*()`; the owning
 * component subscribes with `on*()` and makes its own state change.
 */
import { createWindowEventBus } from "@/lib/window-event-bus";

const openSettings = createWindowEventBus("varagity:open-settings");
const toggleEvidence = createWindowEventBus("varagity:toggle-evidence");
const focusComposer = createWindowEventBus("varagity:focus-composer");

/** Ask the settings drawer to open. */
export function notifyOpenSettings(): void {
  openSettings.notify();
}

/** Subscribe to open-settings requests. */
export function onOpenSettings(listener: () => void): () => void {
  return openSettings.on(listener);
}

/** Ask the evidence rail to toggle. */
export function notifyToggleEvidence(): void {
  toggleEvidence.notify();
}

/** Subscribe to evidence-toggle requests. */
export function onToggleEvidence(listener: () => void): () => void {
  return toggleEvidence.on(listener);
}

/** Ask the chat composer to take focus. */
export function notifyFocusComposer(): void {
  focusComposer.notify();
}

/** Subscribe to focus-composer requests. */
export function onFocusComposer(listener: () => void): () => void {
  return focusComposer.on(listener);
}

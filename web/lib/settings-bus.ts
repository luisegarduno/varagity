/**
 * A tiny window-event bus announcing runtime-settings changes (a PATCH, or a
 * reingest that clears the stale flag); only `QueryBusBridge` subscribes, so
 * every settings reader — drawer, composer quick-toggles, the sidebar's
 * stale indicator — refetches from the one cache entry.
 */
import { createWindowEventBus } from "@/lib/window-event-bus";

const bus = createWindowEventBus("varagity:settings-changed");

/** Announce that the runtime settings changed. */
export function notifySettingsChanged(): void {
  bus.notify();
}

/** Subscribe to settings changes. */
export function onSettingsChanged(listener: () => void): () => void {
  return bus.on(listener);
}

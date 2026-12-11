"use client";

import { useQueryClient } from "@tanstack/react-query";

import { useMountEffect } from "@/hooks/use-mount-effect";
import { onConversationsChanged } from "@/lib/conversations-bus";
import { onGroupsChanged } from "@/lib/groups-bus";
import { queryKeys } from "@/lib/queries";
import { onSettingsChanged } from "@/lib/settings-bus";

// A turn's auto-title is generated in the background and lands a few
// seconds after the turn itself persists, with nothing to announce it —
// so a conversations change gets a second look shortly afterwards.
const AUTO_TITLE_DELAY_MS = 4000;

/**
 * Translates the window buses (`lib/*-bus.ts`) into cache invalidations.
 *
 * Mutating surfaces stay decoupled — they only call `notify*()` — and the
 * refetching is one concern in one always-mounted place instead of a
 * subscription in every reader. Mounted by the root layout, so an
 * invalidation reaches the cache whether or not the sidebar, the drawer, or
 * the corpus page happens to be on screen.
 */
export function QueryBusBridge() {
  const queryClient = useQueryClient();

  // `queryClient` is a context singleton, so the subscriptions are set up
  // once and torn down once — nothing here goes stale between renders.
  useMountEffect(() => {
    let autoTitleTimer: ReturnType<typeof setTimeout> | undefined;

    const invalidateConversations = () =>
      void queryClient.invalidateQueries({ queryKey: queryKeys.conversations });

    const offConversations = onConversationsChanged(() => {
      invalidateConversations();
      clearTimeout(autoTitleTimer);
      autoTitleTimer = setTimeout(invalidateConversations, AUTO_TITLE_DELAY_MS);
    });

    const offGroups = onGroupsChanged(() => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.groups });
    });

    const offSettings = onSettingsChanged(() => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.settings });
      // GRAPH_ENABLED is a drawer setting, and the graph tab and /graph learn
      // it from their own queries (a 403 is the "off" state they render), not
      // from the catalog. Without this they keep saying "turn it on in
      // Settings" after it was, until a remount or a window focus.
      void queryClient.invalidateQueries({ queryKey: queryKeys.graph });
    });

    return () => {
      offConversations();
      offGroups();
      offSettings();
      clearTimeout(autoTitleTimer);
    };
  });

  return null;
}

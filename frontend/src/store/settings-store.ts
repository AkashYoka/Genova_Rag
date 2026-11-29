"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";

export type FontSize = "small" | "medium" | "large";
export type DefaultLanding = "workspace" | "documents";

interface SettingsStore {
  fontSize: FontSize;
  setFontSize: (size: FontSize) => void;
  defaultLanding: DefaultLanding;
  setDefaultLanding: (landing: DefaultLanding) => void;
}

function readLegacyFontSize(): FontSize | null {
  try {
    const legacy = localStorage.getItem("font-size-settings");
    if (!legacy) return null;
    const parsed = JSON.parse(legacy) as { state?: { fontSize?: FontSize } };
    const size = parsed.state?.fontSize;
    if (size === "small" || size === "medium" || size === "large") return size;
  } catch {
    // ignore
  }
  return null;
}

export const useSettingsStore = create<SettingsStore>()(
  persist(
    (set) => ({
      fontSize: "medium",
      setFontSize: (size) => set({ fontSize: size }),
      defaultLanding: "workspace",
      setDefaultLanding: (landing) => set({ defaultLanding: landing }),
    }),
    {
      name: "genova-settings",
      merge: (persisted, current) => {
        const fromStore =
          persisted && typeof persisted === "object"
            ? (persisted as Partial<SettingsStore>)
            : {};

        // Prefer the new store. Only fall back to the legacy key when unset.
        const fontSize =
          fromStore.fontSize ?? readLegacyFontSize() ?? current.fontSize;

        return {
          ...current,
          ...fromStore,
          fontSize,
          defaultLanding: fromStore.defaultLanding ?? current.defaultLanding,
        };
      },
    },
  ),
);

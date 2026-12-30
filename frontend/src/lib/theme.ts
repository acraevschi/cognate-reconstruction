/**
 * Warm Archival Paper (default light) / Warm Carbon (dark) / System theme controller.
 * Follows modern-web-guidance `dark-mode-toggle`: keeps `<meta name="color-scheme">`
 * and `data-theme` synchronized, persists in localStorage, and listens to cross-tab `storage`.
 */

export type ThemePreference = "light" | "dark" | "system";

const STORAGE_KEY = "cognate-ui:theme";

export function readStoredTheme(): ThemePreference {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    if (val === "light" || val === "dark" || val === "system") return val;
  } catch {
    // ignore storage errors
  }
  return "light"; // Warm Archival Paper default (§2.2)
}

export function applyThemePreference(pref: ThemePreference, persist = true): void {
  if (typeof document !== "undefined") {
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (pref === "system") {
      meta?.setAttribute("content", "light dark");
      document.documentElement.removeAttribute("data-theme");
    } else {
      meta?.setAttribute("content", pref);
      document.documentElement.setAttribute("data-theme", pref);
    }
  }
  if (persist) {
    try {
      localStorage.setItem(STORAGE_KEY, pref);
    } catch {
      // ignore storage errors
    }
  }
}

export function subscribeCrossTabTheme(onChange: (pref: ThemePreference) => void): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = (event: StorageEvent) => {
    if (event.key !== STORAGE_KEY) return;
    const next = readStoredTheme();
    applyThemePreference(next, false);
    onChange(next);
  };
  window.addEventListener("storage", handler);
  return () => window.removeEventListener("storage", handler);
}

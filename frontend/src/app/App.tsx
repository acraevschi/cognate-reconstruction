import React, { useEffect } from "react";
import { setWorkbenchAuthToken } from "@/lib/apiClient";
import { FixturesGalleryRoute } from "./FixturesGalleryRoute";
import { MainWorkbenchRoute } from "./MainWorkbenchRoute";
import { PopoutTreeRoute } from "./PopoutTreeRoute";

/**
 * Root SPA router covering `/`, `/tree` (synced pop-out), and `/dev/fixtures` (internal gallery).
 * Captures `?token=` on launch and scrubs it from browser history once stored in memory / HttpOnly cookie.
 */
export function App() {
  useEffect(() => {
    const url = new URL(window.location.href);
    const token = url.searchParams.get("token");
    if (token) {
      setWorkbenchAuthToken(token);
      // Clean token from visible URL on main page while preserving run/owner params
      if (!url.pathname.startsWith("/tree")) {
        url.searchParams.delete("token");
        window.history.replaceState({}, "", url.pathname + url.search + url.hash);
      }
    }
  }, []);

  const pathname = window.location.pathname;
  if (pathname.startsWith("/tree")) {
    return <PopoutTreeRoute />;
  }
  if (pathname.startsWith("/dev/fixtures")) {
    return <FixturesGalleryRoute />;
  }
  return <MainWorkbenchRoute />;
}

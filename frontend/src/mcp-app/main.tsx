import React from "react";
import { createRoot } from "react-dom/client";

// Bundle offline OpenType GPOS IPA fonts + UI chrome fonts cleanly inside single-file HTML
import "@fontsource/gentium-plus/latin-400.css";
import "@fontsource/gentium-plus/latin-ext-400.css";
import "@fontsource/gentium-plus/extra-400.css";
import "@fontsource/gentium-plus/latin-700.css";
import "@fontsource/gentium-plus/latin-ext-700.css";
import "@fontsource/noto-sans-mono/latin-400.css";
import "@fontsource/noto-sans-mono/latin-ext-400.css";
import "@fontsource/inter/latin-400.css";
import "@fontsource/inter/latin-500.css";
import "@fontsource/inter/latin-600.css";

import "@/styles/globals.css";
import { McpTreeApp } from "./McpTreeApp";

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <React.StrictMode>
      <McpTreeApp />
    </React.StrictMode>,
  );
}

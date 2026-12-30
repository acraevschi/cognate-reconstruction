import React from "react";
import ReactDOM from "react-dom/client";

// Bundled offline OpenType GPOS WOFF2 fonts (§2.3 — zero external CDN dependency)
import "@fontsource/gentium-plus/400.css";
import "@fontsource/gentium-plus/400-italic.css";
import "@fontsource/gentium-plus/700.css";
import "@fontsource/noto-sans-mono/400.css";
import "@fontsource/noto-sans-mono/500.css";
import "@fontsource/noto-sans-mono/600.css";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";

import "./styles/globals.css";
import { App } from "./app/App";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);

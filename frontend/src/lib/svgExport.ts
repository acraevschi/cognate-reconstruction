/**
 * Publication Light (default) & Current-Theme SVG / PNG Export (§2.2, §5.2).
 * Pure DOM serializer; works inside standalone web app and pop-out windows.
 */

const PUBLICATION_LIGHT_STYLE = `
  svg {
    background: #FAF8F3;
    --bg: #F6F4EF;
    --surface: #FCFBF8;
    --surface-subtle: #EFECE5;
    --tree-canvas-bg: #FAF8F3;
    --border: #DDD7CA;
    --border-strong: #C5BEB0;
    --fg: #1C1B18;
    --fg-muted: #5C584F;
    --fg-subtle: #7A756A;
    --accent-contact: #7C3AED;
    --accent-contact-soft: rgba(124, 58, 237, 0.14);
    --accent-attention: #B45309;
    --accent-attention-soft: rgba(180, 83, 9, 0.12);
    --accent-focus: #0F766E;
    --accent-focus-soft: rgba(15, 118, 110, 0.11);
    --accent-human: #4338CA;
    --accent-human-soft: rgba(67, 56, 202, 0.11);
    --error: #B91C1C;
    --svg-halo-width: 3px;
    --svg-label-weight: 500;
    --font-ipa-prose: "Gentium Plus", "Charis SIL", "Noto Serif", Georgia, serif;
    --font-ipa-mono: "Noto Sans Mono", "DejaVu Sans Mono", ui-monospace, monospace;
    --font-ui: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    font-family: var(--font-ui);
    color: #1C1B18;
  }
  .svg-halo {
    paint-order: stroke;
    stroke: #FAF8F3;
    stroke-width: 3px;
    stroke-linejoin: round;
  }
  .taxon-label {
    font-family: var(--font-ui);
    font-variant-caps: all-small-caps;
    letter-spacing: 0.04em;
  }
  .ipa-form {
    font-family: var(--font-ipa-prose);
  }
  .ipa-dsl {
    font-family: var(--font-ipa-mono);
    font-variant-ligatures: none;
  }
`;

export function serializeCladogramSvg(
  svgEl: SVGSVGElement,
  options: { publicationLight?: boolean } = {},
): string {
  const publicationLight = options.publicationLight ?? true;
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");

  const viewBox = clone.getAttribute("viewBox");
  if (!viewBox) {
    const rect = svgEl.getBoundingClientRect();
    const w = Math.max(800, Math.round(rect.width || 1000));
    const h = Math.max(480, Math.round(rect.height || 640));
    clone.setAttribute("viewBox", `0 0 ${w} ${h}`);
    clone.setAttribute("width", String(w));
    clone.setAttribute("height", String(h));
  }

  const styleEl = document.createElementNS("http://www.w3.org/2000/svg", "style");
  if (publicationLight) {
    styleEl.textContent = PUBLICATION_LIGHT_STYLE;
  } else {
    const computed = getComputedStyle(document.documentElement);
    const vars = [
      "--bg",
      "--surface",
      "--surface-subtle",
      "--tree-canvas-bg",
      "--border",
      "--border-strong",
      "--fg",
      "--fg-muted",
      "--fg-subtle",
      "--accent-contact",
      "--accent-contact-soft",
      "--accent-attention",
      "--accent-focus",
      "--accent-human",
      "--error",
      "--svg-halo-width",
      "--font-ipa-prose",
      "--font-ipa-mono",
      "--font-ui",
    ];
    const resolved = vars
      .map((v) => `${v}: ${computed.getPropertyValue(v).trim()};`)
      .join("\n");
    const canvasBg = computed.getPropertyValue("--tree-canvas-bg").trim() || "#FAF8F3";
    styleEl.textContent = `svg { background: ${canvasBg}; ${resolved} } .svg-halo { paint-order: stroke; stroke: ${canvasBg}; stroke-width: var(--svg-halo-width, 3px); stroke-linejoin: round; }`;
  }

  clone.insertBefore(styleEl, clone.firstChild);

  const serializer = new XMLSerializer();
  return `<?xml version="1.0" encoding="UTF-8"?>\n${serializer.serializeToString(clone)}`;
}

export function triggerDownloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportCladogramAsSvg(
  svgEl: SVGSVGElement,
  filename: string,
  options: { publicationLight?: boolean } = {},
): void {
  const svgMarkup = serializeCladogramSvg(svgEl, options);
  const blob = new Blob([svgMarkup], { type: "image/svg+xml;charset=utf-8" });
  triggerDownloadBlob(blob, filename.endsWith(".svg") ? filename : `${filename}.svg`);
}

export async function exportCladogramAsPng(
  svgEl: SVGSVGElement,
  filename: string,
  options: { publicationLight?: boolean; scale?: number } = {},
): Promise<void> {
  const scale = options.scale ?? 2;
  const svgMarkup = serializeCladogramSvg(svgEl, options);
  const blob = new Blob([svgMarkup], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);

  try {
    const img = new Image();
    const loaded = new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = (e) => reject(e);
    });
    img.src = url;
    await loaded;

    const vb = svgEl.viewBox.baseVal;
    const width = Math.max(600, Math.round(vb?.width || svgEl.clientWidth || 1000));
    const height = Math.max(400, Math.round(vb?.height || svgEl.clientHeight || 640));

    const canvas = document.createElement("canvas");
    canvas.width = width * scale;
    canvas.height = height * scale;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D context unavailable");
    ctx.scale(scale, scale);
    ctx.fillStyle = (options.publicationLight ?? true) ? "#FAF8F3" : "#171614";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);

    const pngBlob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/png"),
    );
    if (!pngBlob) throw new Error("PNG encoding failed");
    triggerDownloadBlob(pngBlob, filename.endsWith(".png") ? filename : `${filename}.png`);
  } finally {
    URL.revokeObjectURL(url);
  }
}

import { test, expect } from "@playwright/test";
import path from "node:path";

const sample = path.resolve("../data/raw/actual_dataset/train/images/102_JPG.rf.b60a6c6232c38488f347df66eddd0f86.jpg");

for (const viewport of [{ width: 1366, height: 768 }, { width: 1920, height: 1080 }]) {
  const size = `${viewport.width}x${viewport.height}`;
  test(`presentation workspace at ${size}, real prediction and aligned overlays`, async ({ page }) => {
    await page.setViewportSize(viewport);
    await page.goto("/");
    await expect(page.getByRole("status")).toHaveText("Detector ready");
    const typography = await page.evaluate(() => {
      const font = (selector: string) => parseFloat(getComputedStyle(document.querySelector(selector)!).fontSize);
      return {
        title: font("h1"), headings: [...document.querySelectorAll("h2")].map(el => parseFloat(getComputedStyle(el).fontSize)),
        body: font(".panel-description"), button: font(".analyze-button"), metadata: font(".model-details dt"),
        caption: font(".analysis-hint"), zoom: window.devicePixelRatio,
        columns: getComputedStyle(document.querySelector(".workstation-grid")!).gridTemplateColumns.split(" ").length,
      };
    });
    expect(typography.title).toBeGreaterThanOrEqual(28);
    expect(typography.title).toBeLessThanOrEqual(30);
    for (const heading of typography.headings) {
      expect(heading).toBeGreaterThanOrEqual(17);
      expect(heading).toBeLessThanOrEqual(18);
    }
    expect(typography.body).toBeGreaterThanOrEqual(15);
    expect(typography.button).toBeGreaterThanOrEqual(14);
    expect(typography.metadata).toBeGreaterThanOrEqual(13);
    expect(typography.caption).toBeGreaterThanOrEqual(12);
    expect(typography.zoom).toBe(1);
    expect(typography.columns).toBe(3);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.screenshot({ path: `test-results/presentation-${size}-empty.png` });

    await page.getByLabel("Upload X-ray image").setInputFiles(sample);
    await expect(page.getByText("Image ready for analysis", { exact: true })).toBeVisible();
    await expect(page.getByAltText("Original uploaded X-ray")).toBeVisible();
    const responsePromise = page.waitForResponse(response => response.url().endsWith("/analyze") && response.request().method() === "POST");
    await page.getByRole("button", { name: "Analyze image", exact: true }).click();
    const response = await responsePromise;
    expect(response.status()).toBe(200);
    const result = await response.json();
    expect(result.detection_count).toBeGreaterThan(0);
    expect(result.segmentation_available).toBe(true);
    await expect(page.getByText("Analysis complete", { exact: true })).toBeVisible();
    await expect(page.locator(".detection-total>strong")).toHaveText(String(result.detection_count));
    await expect(page.locator(".confidence").first()).toHaveText(`${(result.detections[0].confidence * 100).toFixed(1)}%`);
    await expect(page.locator(".area-value")).toHaveText(`${(result.segmentation.area_fraction * 100).toFixed(2)}%`);
    await expect(page.locator(".segmentation-overlay")).toBeVisible();
    await expect(page.getByLabel("Mask opacity")).toBeVisible();
    await expect(page.getByRole("link", { name: "Download mask", exact: true })).toBeVisible();

    // The original image uses object-fit:contain; the SVGs must use the same
    // centered, aspect-preserving coordinate mapping, even in a wider canvas.
    const layout = await page.evaluate(() => {
      const canvas = document.querySelector(".image-canvas")!.getBoundingClientRect();
      const img = document.querySelector<HTMLImageElement>(".image-canvas img")!;
      const overlays = [...document.querySelectorAll<SVGSVGElement>(".image-canvas svg")];
      const scale = Math.min(canvas.width / img.naturalWidth, canvas.height / img.naturalHeight);
      const x = canvas.x + (canvas.width - img.naturalWidth * scale) / 2;
      const y = canvas.y + (canvas.height - img.naturalHeight * scale) / 2;
      const toolbar = document.querySelector(".viewer-toolbar")!.getBoundingClientRect();
      const viewport = document.querySelector(".image-viewport")!.getBoundingClientRect();
      return {
        imageFit: getComputedStyle(img).objectFit, toolbarBottom: toolbar.bottom, viewerHeight: viewport.height,
        overflow: document.documentElement.scrollWidth > window.innerWidth,
        panelOverflow: [".input-panel", ".results-scroll"].some(selector => {
          const el = document.querySelector(selector)!;
          return el.scrollWidth > el.clientWidth + 1;
        }),
        overlayErrors: overlays.map(svg => {
          const matrix = svg.getScreenCTM()!;
          return Math.max(Math.abs(matrix.a - scale), Math.abs(matrix.d - scale), Math.abs(matrix.e - x), Math.abs(matrix.f - y));
        }),
      };
    });
    expect(layout.imageFit).toBe("contain");
    expect(layout.overflow).toBe(false);
    expect(layout.panelOverflow).toBe(false);
    expect(layout.viewerHeight).toBeGreaterThan(250);
    expect(layout.toolbarBottom).toBeLessThanOrEqual(viewport.height);
    for (const error of layout.overlayErrors) expect(error).toBeLessThan(1);
    await page.screenshot({ path: `test-results/presentation-${size}-analyzed.png` });

    await page.locator(".technical-section>summary").click();
    await expect(page.locator(".technical-details")).toContainText(result.detector_name);
    await expect(page.locator(".technical-details")).toContainText("512 × 512 px");
    await page.getByRole("link", { name: "Research notes & limitations" }).click();
    await expect(page.locator("#research-notes")).toHaveAttribute("open", "");
    await expect(page.locator(".research-body")).toContainText("known letterbox alignment defect");
  });
}

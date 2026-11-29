import { test, expect } from "@playwright/test";
import path from "node:path";

const sample = path.resolve("../data/raw/actual_dataset/train/images/102_JPG.rf.b60a6c6232c38488f347df66eddd0f86.jpg");
const secondSample = path.resolve("../data/raw/actual_dataset/train/images/DFDB0676_JPG.rf.0e9cd254f0ee6d6d9866196399279645.jpg");

test("real upload → cached inference → comparison → download → second image", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/");
  await expect(page.getByRole("status")).toHaveText("Detector ready");
  await expect(page.getByRole("button", { name: "Analyze image", exact: true })).toBeDisabled();
  await page.screenshot({ path: "test-results/workstation-empty.png", fullPage: true });
  await page.getByLabel("Upload X-ray image").setInputFiles(sample);
  await expect(page.getByAltText("Original uploaded X-ray")).toBeVisible();
  const firstResponse = page.waitForResponse(response => response.url().endsWith("/analyze") && response.request().method() === "POST");
  await page.getByRole("button", { name: "Analyze image", exact: true }).click();
  const response = await firstResponse;
  expect(response.status()).toBe(200);
  const result = await response.json();
  expect(result.detection_count).toBeGreaterThan(0);
  expect(result.segmentation_available).toBe(true);
  expect(result.segmentation.model_shape).toEqual([512, 512]);
  expect(result.segmentation.width).toBe(result.image.width);
  expect(result.segmentation.height).toBe(result.image.height);
  await expect(page.getByText("Analysis complete", { exact: true })).toBeVisible();
  await expect(page.getByRole("img", { name: `${result.detection_count} predicted regions` })).toBeVisible();
  await expect(page.getByText(`ROI candidate ${result.detections[0].id}`, { exact: true })).toBeVisible();
  await expect(page.getByRole("img", { name: "Experimental relational segmentation overlay" })).toBeVisible();
  await page.getByLabel("Experimental mask", { exact: true }).uncheck();
  await expect(page.locator(".segmentation-overlay")).toHaveCount(0);
  await page.getByLabel("Experimental mask", { exact: true }).check();
  await page.getByLabel("Mask opacity").fill("60");
  await expect(page.locator(".segmentation-overlay")).toHaveCSS("opacity", "0.6");
  const maskDownload = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download mask", exact: true }).click();
  expect((await maskDownload).suggestedFilename()).toBe("experimental-relational-mask.png");
  await page.getByRole("button", { name: "Original", exact: true }).click();
  await expect(page.getByRole("img", { name: `${result.detection_count} predicted regions` })).toHaveCount(0);
  await expect(page.locator(".segmentation-overlay")).toHaveCount(0);
  await page.getByRole("button", { name: "Analyzed", exact: true }).click();
  await page.getByLabel("ROI boxes").uncheck();
  await expect(page.locator(".box-overlay")).toHaveCount(0);
  await page.getByLabel("ROI boxes").check();
  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect(page.locator(".zoom-controls")).toContainText("125%");
  await page.getByRole("button", { name: "Fit", exact: true }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download", exact: true }).click();
  expect((await download).suggestedFilename()).toBe("xray-roi-analysis.png");
  await page.screenshot({ path: "test-results/workstation-analyzed.png", fullPage: true });
  await page.getByLabel("Upload X-ray image").setInputFiles(secondSample);
  await expect(page.getByText("Analysis complete", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Analyze image", exact: true }).click();
  await expect(page.getByText("Analysis complete", { exact: true })).toBeVisible();
  await expect(page.getByRole("img", { name: "Experimental relational segmentation overlay" })).toBeVisible();
  await expect(page.locator(".segmentation-warning")).toContainText("detector returned no ROI");
  await page.screenshot({ path: "test-results/segmentation-portrait.png", fullPage: true });
  await page.getByRole("button", { name: "Remove image" }).click();
  await expect(page.getByText("Your image workspace")).toBeVisible();
  expect(errors).toEqual([]);
});

test("invalid files are rejected before upload", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Upload X-ray image").setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not an xray") });
  await expect(page.locator(".error-message")).toContainText("Choose a JPEG or PNG");
  await page.getByLabel("Upload X-ray image").setInputFiles({ name: "large.png", mimeType: "image/png", buffer: Buffer.alloc(10 * 1024 * 1024 + 1) });
  await expect(page.locator(".error-message")).toContainText("smaller than 10 MB");
});

test("offline API produces no success state and can reconnect", async ({ page }) => {
  await page.route("**/health", route => route.abort());
  await page.goto("/");
  await expect(page.locator(".connection-banner")).toContainText("inference API is offline");
  await page.getByLabel("Upload X-ray image").setInputFiles(sample);
  await expect(page.getByRole("button", { name: "Analyze image", exact: true })).toBeDisabled();
  await expect(page.getByText("Analysis complete", { exact: true })).toHaveCount(0);
  await page.unroute("**/health");
  await page.getByRole("button", { name: "Reconnect" }).click();
  await expect(page.getByRole("status")).toHaveText("Detector ready");
});

test("service failure is shown and a retry performs real inference", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("status")).toHaveText("Detector ready");
  await page.getByLabel("Upload X-ray image").setInputFiles(sample);
  await page.route("**/analyze", route => route.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ detail: "Test-only simulated service failure." }) }), { times: 1 });
  await page.getByRole("button", { name: "Analyze image", exact: true }).click();
  await expect(page.locator(".error-message")).toContainText("Test-only simulated service failure");
  await page.getByRole("button", { name: "Retry analysis", exact: true }).click();
  await expect(page.getByText("Analysis complete", { exact: true })).toBeVisible();
});

test("simulated empty result and loading state are honest about no detection", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("status")).toHaveText("Detector ready");
  await page.getByLabel("Upload X-ray image").setInputFiles(sample);
  await page.route("**/analyze", async route => {
    // Explicit test double for a rare response state; no model claim is made.
    await new Promise(resolve => setTimeout(resolve, 500));
    await route.fulfill({ status: 200, json: {
      request_id: "test-empty", stage: "yolo_roi_detection", image: { filename: "test.jpg", width: 3264, height: 2448 },
      detections: [], detection_count: 0, processing_ms: 500, confidence_threshold: .25,
      detector_sha256: "test-only", annotated_image: "data:image/png;base64,", annotation_size: [1600, 1200],
      segmentation_available: false, classification_available: false, warnings: ["Test-only simulated empty response"]
    } });
  });
  await page.getByRole("button", { name: "Analyze image", exact: true }).click();
  await expect(page.getByText("Running analysis", { exact: true })).toBeVisible();
  await expect(page.getByText("No regions detected", { exact: true })).toBeVisible();
  await expect(page.getByText(/does not rule out a tumour/).first()).toBeVisible();
});

test("mobile layout has no horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByRole("status")).toHaveText("Detector ready");
  await expect(page.getByRole("heading", { name: "X-ray region analysis" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: "test-results/workstation-mobile.png", fullPage: true });
});

test("detector results remain usable when optional segmentation is unavailable", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("status")).toHaveText("Detector ready");
  await page.getByLabel("Upload X-ray image").setInputFiles(sample);
  // Explicit response mock covers graceful degradation. Backend tests verify
  // the real engine also returns detections when the head raises an error.
  await page.route("**/analyze", async route => route.fulfill({ status: 200, json: {
    request_id: "test-head-failure", stage: "yolo_roi_detection", image: { filename: "test.jpg", width: 3264, height: 2448 },
    detections: [{ id: 1, label: "Test-only ROI", confidence: .8, box: [100, 200, 400, 500] }], detection_count: 1,
    processing_ms: 100, confidence_threshold: .25, detector_sha256: "test-only", detector_name: "test-only",
    annotated_image: "data:image/png;base64,", annotation_size: [1600, 1200], segmentation_available: false, segmentation: null,
    classification_available: false, warnings: ["Segmentation failed for this image. Detector results remain available; no substitute mask was generated."]
  } }));
  await page.getByRole("button", { name: "Analyze image", exact: true }).click();
  await expect(page.getByText("Analysis complete", { exact: true })).toBeVisible();
  await expect(page.getByText("ROI candidate 1", { exact: true })).toBeVisible();
  await expect(page.locator(".segmentation-warning")).toContainText("Detector results remain available");
  await expect(page.getByLabel("Experimental mask", { exact: true })).toHaveCount(0);
  await expect(page.locator(".segmentation-overlay")).toHaveCount(0);
});

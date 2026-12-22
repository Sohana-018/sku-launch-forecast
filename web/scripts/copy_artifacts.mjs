import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(webRoot, "..");
const fullCodeDir = path.join(repoRoot, "FULL_CODE");
const artifactsDir = path.join(fullCodeDir, "artifacts");
const outDir = path.join(webRoot, "public", "artifacts");

const REQUIRED_FILES = [
  path.join(artifactsDir, "calibration.json"),
  path.join(artifactsDir, "dev_holdout.json"),
  path.join(artifactsDir, "metrics_final.json"),
  path.join(artifactsDir, "naive_rule_dev.json"),
  path.join(artifactsDir, "R4_dev_predictions.csv"),
  path.join(artifactsDir, "products.csv"),
  path.join(artifactsDir, "summary.csv"),
  path.join(artifactsDir, "holiday_weeks.csv"),
  path.join(artifactsDir, "uncertainty_signal_ranking.json"),
  path.join(fullCodeDir, "buy.csv"),
  path.join(fullCodeDir, "explanations.csv"),
  path.join(fullCodeDir, "least_confident_10.csv"),
  path.join(repoRoot, "submission", "R4_predictions.csv"),
];

fs.mkdirSync(outDir, { recursive: true });

// Discover all artifacts/*.json and artifacts/*.csv dynamically, plus ensure required files exist.
const filesToCopy = new Set(REQUIRED_FILES);
if (fs.existsSync(artifactsDir)) {
  for (const entry of fs.readdirSync(artifactsDir, { withFileTypes: true })) {
    if (entry.isFile() && (entry.name.endsWith(".json") || entry.name.endsWith(".csv"))) {
      filesToCopy.add(path.join(artifactsDir, entry.name));
    }
  }
}

for (const src of filesToCopy) {
  const fileName = path.basename(src);
  if (!fs.existsSync(src)) {
    console.error(`Missing required artifact file: ${fileName} (expected at ${src})`);
    process.exit(1);
  }
  const dest = path.join(outDir, fileName);
  fs.copyFileSync(src, dest);
}

console.log(`Copied ${filesToCopy.size} artifact file(s) into web/public/artifacts/`);

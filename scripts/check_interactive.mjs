// Checks the JavaScript in interactive/src/core.js against values computed by the Python implementation.
//   uv run python scripts/build_interactive.py && node scripts/check_interactive.mjs
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const CT = createRequire(import.meta.url)(join(root, "interactive/src/core.js"));
const data = JSON.parse(readFileSync(join(root, "interactive/data/models.json")));
const reference = JSON.parse(readFileSync(join(root, "interactive/data/reference.json")));

let worst = 0, failed = false;
const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);
for (const spec of data.models) {
  const walk = new CT.Walk(data.task, new CT.Model(spec));
  const ref = reference[spec.key];
  let modelWorst = 0, wrongAnswer = 0;
  ref.rows.forEach((row, t) => {
    if (t > 0) walk.press(ref.tokens[t - 1]);
    const now = walk.history[walk.history.length - 1];
    const pairs = [[now.carried.strength, row.strength_carried], [now.unchanged.strength, row.strength_unchanged]];
    row.p.forEach((p, k) => pairs.push([now.p[k], p]));
    // Changes in probability are compared relative to the largest one in the row.
    const scaleC = Math.max(...row.dp_carried.map(Math.abs)), scaleU = Math.max(...row.dp_unchanged.map(Math.abs));
    row.dp_carried.forEach((v, k) => pairs.push([now.carried.dp[k] / scaleC + 2, v / scaleC + 2]));
    row.dp_unchanged.forEach((v, k) => pairs.push([now.unchanged.dp[k] / scaleU + 2, v / scaleU + 2]));
    for (const [a, b] of pairs) modelWorst = Math.max(modelWorst, rel(a, b));
    if (now.says !== now.answer) wrongAnswer += 1;
  });
  const last = walk.history[walk.history.length - 1];
  console.log(`${spec.key}: largest relative difference ${modelWorst.toExponential(1)} over ${ref.rows.length} steps; ` +
    `after ${ref.tokens.length} tokens carried strength ${last.carried.strength.toExponential(3)}, match ${last.carried.match.toFixed(3)}, ` +
    `unchanged match ${last.unchanged.match.toFixed(3)}; wrong answers ${wrongAnswer}`);
  worst = Math.max(worst, modelWorst);
  if (modelWorst > 1e-5) failed = true;
}
console.log(failed ? "FAILED" : `ok: JavaScript matches Python to ${worst.toExponential(1)}`);
process.exit(failed ? 1 : 0);

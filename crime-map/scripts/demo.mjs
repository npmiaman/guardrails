// Starts the camera demo's engine. The dashboard itself runs with `npm run dev`.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";

const guardrails = process.env.GUARDRAILS_DIR ?? "C:/dev/gr/predict";
const python = process.env.GUARDRAILS_PYTHON ?? "C:/dev/guardrails/.venv/Scripts/python.exe";

for (const [name, path] of Object.entries({ GUARDRAILS_DIR: guardrails, GUARDRAILS_PYTHON: python })) {
  if (!existsSync(path)) {
    console.error(`${path} was not found. Set ${name} to where it is.`);
    process.exit(1);
  }
}
console.log("Loading the models. This takes about 20 seconds.");
const engine = spawn(python, ["-u", "demo/engine.py", guardrails], { stdio: "inherit", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
engine.on("exit", (code) => process.exit(code ?? 1));

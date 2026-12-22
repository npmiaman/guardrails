import { test } from "node:test";
import assert from "node:assert/strict";
import { claudeProgram } from "./claude-path.ts";

test("finds the claude program on each system", () => {
  const npm = "C:\\Users\\me\\AppData\\Roaming\\npm";
  const behind = `${npm}\\node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe`;
  const has = (...files: string[]) => (file: string) => files.includes(file);
  assert.equal(claudeProgram({ PATH: "/usr/bin" }, false, has()), "claude");
  assert.equal(claudeProgram({ CLAUDE_PATH: "D:\\claude.exe", PATH: npm }, true, has()), "D:\\claude.exe");
  assert.equal(claudeProgram({ Path: `C:\\Windows;${npm}` }, true, has(`${npm}\\claude.cmd`, behind)), behind);
  assert.equal(claudeProgram({ PATH: "C:\\tools" }, true, has("C:\\tools\\claude.exe")), "C:\\tools\\claude.exe");
  assert.equal(claudeProgram({ PATH: npm }, true, has(`${npm}\\claude.cmd`)), "claude");
});

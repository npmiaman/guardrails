import "server-only";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { claudeProgram } from "./claude-path";

const MODEL = process.env.CHAT_MODEL ?? "sonnet";
const LIMIT = 120_000;
const PROGRAM = claudeProgram(process.env, process.platform === "win32", existsSync);

/**
 * Asks the `claude` program on this computer, which must be logged in, and gives its words as they arrive.
 * It gets no tools, no settings and an empty folder, so all it can do is write an answer.
 */
export async function* askClaude(rules: string, prompt: string, signal: AbortSignal): AsyncGenerator<string> {
  const empty = await mkdtemp(path.join(tmpdir(), "crime-chat-"));
  const child = spawn(PROGRAM, ["-p", "--safe-mode", "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--no-chrome", "--model", MODEL, "--effort", "low",
    "--output-format", "stream-json", "--include-partial-messages", "--verbose", "--system-prompt", rules],
  { cwd: empty, stdio: ["pipe", "pipe", "ignore"], signal: AbortSignal.any([signal, AbortSignal.timeout(LIMIT)]) });
  const failed = new Promise<Error | null>((done) => {
    child.on("error", (e: NodeJS.ErrnoException) => done(e.code === "ENOENT" ? new Error("The claude program is not installed on this computer.") : e));
    child.on("close", () => done(null));
  });
  child.stdin.on("error", () => { /* It stopped before reading everything. The reason comes from `failed`. */ });
  child.stdin.end(prompt);
  let finished = false;
  try {
    for await (const line of createInterface({ input: child.stdout })) {
      let e;
      try { e = JSON.parse(line); } catch { continue; }
      if (e.type === "stream_event" && e.event?.delta?.type === "text_delta") yield e.event.delta.text;
      if (e.type === "result") {
        if (e.is_error) throw new Error(typeof e.result === "string" && e.result ? e.result : "Claude could not answer.");
        finished = true;
      }
    }
    const error = await failed;
    if (!finished) throw error ?? new Error("Claude gave no answer. Run `claude` in a terminal to check that it is logged in.");
  } finally {
    child.kill();
    await rm(empty, { recursive: true, force: true });
  }
}

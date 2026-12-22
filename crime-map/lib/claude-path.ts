import path from "node:path";

/**
 * Where the `claude` program is. On Windows npm installs it as `claude.cmd`, which Node cannot start without a shell,
 * and a shell would mangle the rules passed on the command line. So the program behind it is started instead.
 * CLAUDE_PATH, when set, wins.
 */
export function claudeProgram(env: Record<string, string | undefined>, windows: boolean, exists: (file: string) => boolean): string {
  if (env.CLAUDE_PATH) return env.CLAUDE_PATH;
  if (!windows) return "claude";
  const folders = (env.PATH ?? env.Path ?? "").split(";").filter(Boolean);
  for (const folder of folders) {
    const own = path.win32.join(folder, "claude.exe");
    if (exists(own)) return own;
    const behind = path.win32.join(folder, "node_modules", "@anthropic-ai", "claude-code", "bin", "claude.exe");
    if (exists(path.win32.join(folder, "claude.cmd")) && exists(behind)) return behind;
  }
  return "claude";
}

// Captures the exact tool list and system prompt sent to the model on every model call, and makes the
// system prompt reproducible: removes ~/.claude/CLAUDE.md (personal note, unrelated to the task) and pins the date.
// Snapshots go to OpenCode's DB (table kv, key plugin:<id>:tool-snapshots/<session id>/<n>); build_dataset.py reads them.
import { Plugin } from "@opencode/plugin"
import { readFileSync } from "node:fs"

// config.json: {"pinned_date": "Fri Nov 27 2026"}; written by scripts/setup_full_run.sh
const config = JSON.parse(readFileSync(new URL("./config.json", import.meta.url), "utf8"))
// Evaluation runs (apps-train): when set, this text replaces OpenCode's whole system prompt (the training one).
const systemPrompt = process.env.APPS_SYSTEM_PROMPT
// Tool runs (apps-train): when set, only these tools (comma-separated names) are sent to the model. Permissions
// cannot do it: OpenCode 2.3.2 sends `skill` and `opencode_worktree_remove` even with everything denied.
const onlyTools = process.env.APPS_TOOLS?.split(",")

function clean(text: string): string {
  return text
    .replace(/Instructions from: [^\n]*\/\.claude\/CLAUDE\.md\n[\s\S]*?(?=Today's date:)/, "")
    .replace(/Today's date: [^\n]*/, `Today's date: ${config.pinned_date}`)
}

export default Plugin.define({
  id: "capture-tool-schemas",

  async setup(ctx) {
    const counters = new Map<string, number>()

    await ctx.session.hook("context", async (event) => {
      if (systemPrompt) {
        event.system.splice(0, event.system.length, { type: "text", text: systemPrompt })
      }
      for (const part of event.system) {
        if (part.type === "text") part.text = clean(part.text)
      }

      if (onlyTools) {
        for (const name of Object.keys(event.tools)) {
          if (!onlyTools.includes(name)) delete event.tools[name]
        }
      }

      const index = counters.get(event.sessionID) ?? 0
      counters.set(event.sessionID, index + 1)

      const tools = Object.entries(event.tools).map(
        ([name, definition]) => ({
          type: "function",
          function: {
            name,
            description: definition.description,
            parameters: definition.input
          }
        })
      )

      await ctx.storage.set(
        `tool-snapshots/${event.sessionID}/${index}`,
        {
          session_id: event.sessionID,
          request_index: index,
          tools,
          system: event.system
        }
      )
    })
  }
})

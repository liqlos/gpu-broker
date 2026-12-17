import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";

const TAIL_CHARS = 24000;
const PREVIOUS_CHARS = 8000;

let window = 0;
let target = 0;

function headerNumber(headers, name) {
  const value = headers?.[name] ?? headers?.[name.toLowerCase()];
  const number = Number.parseInt(value, 10);
  return Number.isFinite(number) && number > 0 ? number : 0;
}

function effective() {
  return target > 0 && (window === 0 || target < window) ? target : window;
}

function apply(ctx) {
  const size = effective();
  const model = ctx.model;
  if (size > 0 && model && model.contextWindow !== size) {
    model.contextWindow = size;
  }
}

function addFile(name, args, read, modified) {
  const path = typeof args?.path === "string" ? args.path : undefined;
  if (!path) return;
  if (name === "read") read.add(path);
  if (name === "write" || name === "edit") modified.add(path);
}

function fileLists(preparation) {
  const read = new Set(preparation.fileOps?.read ?? []);
  const modified = new Set([...(preparation.fileOps?.edited ?? []), ...(preparation.fileOps?.written ?? [])]);
  for (const message of preparation.turnPrefixMessages ?? []) {
    if (message.role === "toolResult") {
      for (const call of message.nestedCalls?.calls ?? []) addFile(call.name, call.arguments, read, modified);
      continue;
    }
    if (message.role !== "assistant" || !Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (block?.type === "toolCall") addFile(block.name, block.arguments, read, modified);
    }
  }
  return { read: [...read].filter((path) => !modified.has(path)).sort(), modified: [...modified].sort() };
}

function mechanicalSummary(preparation) {
  const parts = ["The earlier part of this session was removed to free context, without a model-written summary. Below are the earlier summary, the files touched and the end of the removed conversation. Re-read a file before relying on its contents, and continue the assigned task from where the conversation ends."];
  if (preparation.previousSummary) {
    parts.push(`<previous-summary>\n${preparation.previousSummary.slice(0, PREVIOUS_CHARS)}\n</previous-summary>`);
  }
  const files = fileLists(preparation);
  if (files.read.length) parts.push(`<read-files>\n${files.read.join("\n")}\n</read-files>`);
  if (files.modified.length) parts.push(`<modified-files>\n${files.modified.join("\n")}\n</modified-files>`);
  const removed = [...(preparation.messagesToSummarize ?? []), ...(preparation.turnPrefixMessages ?? [])];
  const text = serializeConversation(convertToLlm(removed));
  if (text) parts.push(`<removed-conversation-end>\n${text.length > TAIL_CHARS ? text.slice(-TAIL_CHARS) : text}\n</removed-conversation-end>`);
  return parts.join("\n\n");
}

export default function (pi) {
  pi.on("after_provider_response", (event, ctx) => {
    const size = headerNumber(event.headers, "x-context-window");
    if (size === 0) return;
    window = size;
    target = headerNumber(event.headers, "x-context-target");
    apply(ctx);
  });

  pi.on("turn_start", (event, ctx) => {
    apply(ctx);
  });

  pi.on("session_before_compact", (event) => {
    if (event.reason !== "overflow" && target === 0) return;
    const { preparation } = event;
    return { compaction: { summary: mechanicalSummary(preparation), firstKeptEntryId: preparation.firstKeptEntryId, tokensBefore: preparation.tokensBefore } };
  });
}

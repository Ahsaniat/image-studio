export type PromptValidation =
  | { ok: true }
  | { ok: false; reason: "empty" | "moderation" };

// The moderation word list is enforced on the Hono server so it does not
// ship in the browser bundle. The client only blocks empty prompts; a
// moderated prompt comes back as a 400 with MODERATION_REJECT_MESSAGE.
export function validatePrompt(prompt: string): PromptValidation {
  if (prompt.trim().length === 0) return { ok: false, reason: "empty" };
  return { ok: true };
}

export const MODERATION_REJECT_MESSAGE =
  "This prompt can't be generated. Please try a different one.";

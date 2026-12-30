import { stepById, type Quiz } from "../journey/steps";

// Several of the older journey steps only have a quiz on their full page.
// Keep the short checks here independent of those pages and their controls.
function check(q: string, yes: string, no: string, why: string, first = false): Quiz {
  const options = [{ t: yes, ok: true, why }, { t: no, why }];
  return { q, options: first ? options : options.reverse() };
}

const extra: Record<string, Quiz> = {
  position: check("Two tokens move along together. What changes about the angle between their hands?",
    "It stays the same.", "It gets larger.", "Both hands turn by the same amount, so the difference stays the same."),
  shares: check("If every score rises by the same amount, what happens to the shares?",
    "They stay the same.", "They all rise.", "The gaps between the scores decide the shares.", true),
  blend: check("Which list do we multiply by each token’s share?",
    "Its value", "Its key", "The key helps decide the share. The value is what the token offers."),
  heads: check("Can two heads give most of their attention to different tokens?",
    "Yes", "No", "Each head makes its own query and compares it with the keys it uses.", true),
  addattn: check("What happens to the old notes when the new information arrives?",
    "The update is added to them.", "The update replaces them.", "Adding keeps a path for what was there before."),
  mlp: check("Can the MLP read another token’s notes directly?",
    "No", "Yes", "The MLP works on one list at a time. Attention brings in information from other tokens.", true),
  neurons: check("A detector pushes the guess towards one token. Is that its only job?",
    "We can’t tell from one example.", "Yes, it recognises just that token.", "A detector can influence many tokens at once."),
  confidence: check("Must the final favourite become more likely after every layer?",
    "No", "Yes", "Each layer can change the guess in either direction.", true),
  filter: check("What does a lower temperature do to two unequal scores?",
    "It makes the favourite relatively more likely.", "It makes their chances more alike.", "Dividing by a smaller positive number widens the gap."),
  memory: check("What can a model reuse when earlier tokens can only look back and the text is extended?",
    "Earlier keys and values", "The last guess", "Earlier tokens cannot see the new token, so their keys and values can stay.", true),
};

export const quizFor = (id: string) => stepById[id]?.quiz ?? extra[id];

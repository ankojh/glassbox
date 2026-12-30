/**
 * What people type who do not know the technical name yet, by the id of the topic (concepts.ts) that answers it.
 * Learn and command search both use it. Say the same thing in a few ways: each word of a question has to be in here.
 */
export const EVERYDAY: Record<string, readonly string[]> = {
  llm: ["why does it make things up", "why does the AI model invent facts, lie or hallucinate", "hallucination", "is it thinking", "does it understand me", "how does it work", "how does AI or a chatbot like ChatGPT work", "is it true", "why is it wrong"],
  flow: ["where do I start", "where should I begin", "I am new here", "beginner", "how does it write an answer", "what happens to my text", "what happens when I press generate"],
  autoregressive: ["why does it write one word at a time", "how does it write sentences"],
  token: ["why can't it count letters", "why can it not spell", "why is it bad at maths and spelling", "how does it read my text", "how many words"],
  special: ["how does it know who is speaking", "how does it know it is a chat", "system prompt"],
  embedding: ["how does it know what words mean", "does it understand words", "words with similar meaning"],
  position: ["how does it know the word order"],
  attention: ["how does it remember what I said", "how does it know what a word refers to", "what does it look at"],
  mlp: ["where does it store facts", "how does it know facts"],
  kv: ["why is the first word slow", "why does it get slower or use more memory"],
  temperature: ["why different answers each time", "why does it give a different answer every time", "make it more creative", "less random", "more random"],
  penalties: ["why does it repeat itself", "stop it repeating the same words"],
  seed: ["get the same answer again", "how do I get the same answer every time"],
  params: ["what is inside the model", "how big is the model", "how big is it", "what did it learn"],
  gradient: ["can I teach it something new", "can I change what it knows", "how does it learn", "how do I train it"],
  "learns-from-you": ["does it learn from what I type", "does it learn from me", "does it learn from my text", "does the model learn while it writes", "does it learn from our chat or conversation", "does it save or remember what I typed"],
  forgetting: ["why does it forget what it learned"],
  "long-context": ["why does it forget what I said", "why does it forget the start of a long chat", "can it read my whole document", "how much text can it read"],
  rag: ["ask questions about my own documents", "look things up in my files"],
  attribution: ["why did it say that", "why did it answer that", "which words mattered"],
  runtime: ["why is it slow", "make it faster", "how much memory does it need"],
  "with-without": ["what did my change do", "did my change do anything"],
  builder: ["make my own model", "build my own AI"],
  quant: ["make the model smaller"],
  finding: ["what does this word mean", "I am lost", "help me"],
};

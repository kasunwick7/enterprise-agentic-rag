# ADR 003 — Provider-agnostic LLM layer

## Context
Development uses Google's free tier (`gemini-3.5-flash-lite`, `gemma-4-31b-it`), which has tight
rate limits and models with different capabilities. We must be able to switch to OpenAI,
Anthropic or a local open-source model (Ollama) by configuration alone, and survive a provider
outage.

## Decision
1. **Model slots, not models.** Code asks for a *role*, never a model name:

   | Slot          | Used for                                   | Needs                  |
   |---------------|--------------------------------------------|------------------------|
   | `router`      | supervisor intent + routing                | fast, structured output |
   | `guard`       | injection / safety classification, grounding checks | fast, cheap   |
   | `worker`      | RLM batch analysis, summarisation, tool calls | cheap, parallel |
   | `memory`      | what to note about the user (Phase 10) | small, structured |
   | `judge`       | grades answers in the evaluation suite (Phase 10) | not the answer model |
   | `synthesizer` | final user-facing answer                   | best quality, streaming |

   Each slot is configured with a `provider:model` string, e.g.
   `LLM__SYNTHESIZER__MODEL=google_genai:gemma-4-31b-it`, plus an ordered list of fallbacks.
2. **A provider registry** maps each provider to its LangChain integration package and the name
   of its API-key argument. Models are built with LangChain's `init_chat_model`. Integration
   packages for providers we don't use are optional extras, not hard dependencies.
3. **Structured output strategy is per model:** `native` (the provider's tool/JSON-schema
   support) or `json_prompt` (schema in the prompt → parse → validate with Pydantic → one
   repair retry with the validation error). Models whose tool calling is unreliable use
   `json_prompt`.
4. **Fallbacks are applied after binding.** `with_fallbacks()` returns a wrapper that no longer
   has `bind_tools` / `with_structured_output`, so our `ModelHandle` binds tools or a schema to
   *each* candidate model first and only then chains them with `with_fallbacks()`.

## Default model choice (free tier)
- `router`, `guard`, `worker` → `gemini-3.5-flash-lite`: low latency, native structured output,
  the most generous free quota; these slots run many times per request.
- `synthesizer` → `gemini-3.5-flash-lite`, with `gemma-4-31b-it` as fallback.

  *Revised in Phase 3 from measurements.* The first choice was Gemma 4 31B as primary (a larger
  model for the one call the user reads). LangSmith traces of live turns showed Gemma taking
  ~32 s per answer when it succeeded, and failing with `503 UNAVAILABLE` (high demand) or
  `504 DEADLINE_EXCEEDED` after 49-60 s in 2 of 3 turns; the Flash-Lite fallback then answered
  in 1-6 s with comparable, well-cited answers. A minute's wait is worse for users than the
  quality difference, so the order was swapped. Gemma stays as the fallback because its free
  quota is separate from Flash-Lite's: a Flash-Lite rate limit (429) still gets an answer.

## Consequences
- Moving to paid models later is an `.env` change.
- `json_prompt` costs extra tokens and an occasional repair call; it is the price of supporting
  weaker models.
- We must test each slot's prompts against every model we configure; capability differences are
  real and are not hidden by the abstraction.

# chat.jl — chat prompt rendering and reply-channel splitting contract.
#
# Each model family in `src/models/` implements:
#   chat_prompt(config, messages; options...) -> String
#   reply_channels(config) -> (; start, markers = (text => channel, ...))
#
# OpenAI-style messages (a role and content, either a string or text parts) go
# in, and prompt text comes out for the checkpoint's tokenizer. Options carry
# template variables (`enable_thinking`, `reasoning_effort`, …); each family
# reads its own and ignores the rest.

content_text(c::AbstractString) = String(c)
content_text(parts::AbstractVector) = join(p["text"] for p in parts if get(p, "type", "text") == "text")

function chat_prompt end

# Default reply channels: plain answer text, no reasoning markers.
reply_channels(config) = (start = :content, markers = ())

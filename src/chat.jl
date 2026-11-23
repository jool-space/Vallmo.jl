# chat.jl — a conversation as the prompt text each family was trained on, as
# its checkpoint's chat template renders it: OpenAI-style messages (a role
# and a content, a string or text parts) in, text out, which a tokenizer
# then reads, special tokens and all. The options are the template's
# variables as a request names them; a family reads the ones its template
# has and ignores the rest.
#
#     chat_prompt(config, messages; options...) -> String
#
# And a reply read back: which of its tokens are reasoning and which the
# answer (`reply_channels`), as an OpenAI-style reply has them apart.

content_text(c::AbstractString) = String(c)
content_text(parts::AbstractVector) = join(p["text"] for p in parts if get(p, "type", "text") == "text")

# Qwen3.5: `<|im_start|>role\n…<|im_end|>\n` and the assistant's header to
# go on from. History never carries thought: the template strips assistant
# think blocks. `enable_thinking = false` prefills an empty think block, so
# the model sees thinking as over and answers directly.
function chat_prompt(::Qwen35.Config, messages; enable_thinking = true, _...)
    io = IOBuffer()
    for m in messages
        text = content_text(m["content"])
        m["role"] == "assistant" && (text = replace(text, r"<think>.*?</think>\s*"s => ""))
        print(io, "<|im_start|>", m["role"], "\n", text, "<|im_end|>\n")
    end
    print(io, "<|im_start|>assistant\n")
    enable_thinking === true || print(io, "<think>\n\n</think>\n\n")
    String(take!(io))
end

# What a family's reply says where: the markers of its output, as text, that
# open its reasoning or its answer or close either (`:none`, whose tokens
# say nothing), and the channel a reply starts in.
#
#     reply_channels(config) -> (; start, markers = (text => channel, ...))

reply_channels(::Qwen35.Config) = (start = :content, markers = ("<think>" => :reasoning, "</think>" => :content))

# Inkling 2 (the checkpoint's chat_template.jinja, its text messages): each
# message a role token then a content block per text, `<|end_message|>`
# closing each, an assistant's turn ended by `<|content_model_end_sampling|>`;
# the thinking effort a system line before the first message that is not the
# system's. There is no header to go on from: the model writes its own.
const INKLING_ROLES = Dict("user" => "<|message_user|>", "assistant" => "<|message_model|>",
                           "system" => "<|message_system|>", "tool" => "<|message_tool|>")
const INKLING_EFFORTS = Dict("none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7,
                             "high" => 0.9, "xhigh" => 0.99, "max" => 0.99)

# A reply is messages of the model's: `<|message_model|>`, then
# `<|content_thinking|>` or `<|content_text|>` and the message's text, closed
# by `<|end_message|>`.
reply_channels(::Inkling2.Config) = (start = :none,
    markers = ("<|content_thinking|>" => :reasoning, "<|content_text|>" => :content, "<|end_message|>" => :none))

function chat_prompt(::Inkling2.Config, messages; reasoning_effort = nothing, _...)
    effort = reasoning_effort === nothing ? 0.9 :
             reasoning_effort isa AbstractString ? INKLING_EFFORTS[strip(reasoning_effort)] : Float64(reasoning_effort)
    0 <= effort <= 0.99 || throw(ArgumentError("reasoning_effort must be in [0, 0.99], not $effort"))
    effort_line = "<|message_system|><|content_text|>Thinking effort level: $(effort == 0 ? "0" : effort)<|end_message|>"
    io = IOBuffer()
    said = false
    for m in messages
        role = m["role"]
        haskey(INKLING_ROLES, role) || throw(ArgumentError("unknown message role $(repr(role))"))
        role == "system" || said || (print(io, effort_line); said = true)
        head = INKLING_ROLES[role]
        thought = get(m, "reasoning_content", nothing)
        role == "assistant" && !isnothing(thought) && !isempty(thought) &&
            print(io, head, "<|content_thinking|>", thought, "<|end_message|>")
        content = m["content"]
        # An assistant's empty text beside its thought is not written.
        texts = content isa AbstractString ? (isempty(content) && !isnothing(thought) && !isempty(thought) ? () : (content,)) :
                (p["text"] for p in content if get(p, "type", "text") in ("text", "input_text"))
        for text in texts
            print(io, head, "<|content_text|>", text, "<|end_message|>")
        end
        role == "assistant" && print(io, "<|content_model_end_sampling|>")
    end
    said || print(io, effort_line)
    String(take!(io))
end

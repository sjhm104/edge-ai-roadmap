---
title: Step 3 · Thinking 模式流式分离器、GBNF 语法约束与强类型 Tool Calling 调度
description: 零省略完整 C++17 实现：跨 Token 边界安全的 ThinkingSplitter 有限状态机、工业设备控制 ToolRegistry、动态 GBNF 语法生成器、Qwen3.5/Qwen4 ChatML 模板与零依赖 JSON 解析执行器。
---

# Step 3：Thinking 模式流式分离器、GBNF 语法约束与强类型 Tool Calling 调度

这一步把端侧大模型从“会吐文字的聊天玩具”升级为**可靠、可控、可审计的工业控制组件**。作为有通信规约经验的工程师，你会对下面两个设计感到无比亲切：

1. **流式 `<think>...</think>` 状态机 ≈ 串口/TCP 帧头帧尾防半包状态机**：BPE 分词器不会体贴地把 `<think>` 放进同一个 Token，它完全可能吐出 `"<t"` → `"hi"` → `"nk>"`。只要做一次“最大前缀后缀回溯缓存”，就能在**实时零卡顿流式输出**的前提下，把思考链与最终回答 100% 无损分离。
2. **GBNF 语法约束 + 参数强类型校验 ≈ 工业规约 ASN.1 / 帧格式白名单**：把模型 logits 严格锁死在合法工具名、合法参数键名、枚举值与数值语法集合里，彻底根除“大模型忘写右花括号”或“幻觉出不存在的控制指令”。

---

## 1. `include/thinking_splitter.hpp` 与 `src/thinking_splitter.cpp`

### `include/thinking_splitter.hpp`

```cpp
#pragma once

#include <functional>
#include <string>
#include <string_view>

namespace edgellm {

using DeltaCallback = std::function<void(std::string_view delta)>;

// 跨 Token 边界安全的 <think>...</think> 流式分离有限状态机
// 兼容三种常见场景：
//   1. Prompt 注入 <think>\n（传 start_in_thinking=true）
//   2. 模型自行吐出 <think>...</think>（即使被拆成 "<th" + "ink>"）
//   3. 非思考模式（直接输出正文或空 <think>\n\n</think>\n\n 后接正文）
class ThinkingSplitter {
public:
    explicit ThinkingSplitter(std::string open_tag = "<think>",
                              std::string close_tag = "</think>",
                              bool start_in_thinking = false,
                              bool trim_leading_ws_after_close = true);

    void reset(bool start_in_thinking = false);

    void feed(std::string_view chunk,
              const DeltaCallback& on_thinking,
              const DeltaCallback& on_answer);

    // 流结束时冲刷残留缓冲（避免半截普通文本 "<th" 被吞掉）
    void finish(const DeltaCallback& on_thinking,
                const DeltaCallback& on_answer);

    bool in_thinking() const noexcept { return state_ == State::InsideThinking; }
    bool saw_thinking_block() const noexcept { return saw_thinking_; }
    const std::string& thinking_text() const noexcept { return thinking_text_; }
    const std::string& answer_text() const noexcept { return answer_text_; }

private:
    enum class State {
        Outside,
        InsideThinking,
        AfterThinking,
    };

    static size_t longest_suffix_prefix_match(std::string_view buf, std::string_view tag);
    void emit_thinking(std::string_view text, const DeltaCallback& cb);
    void emit_answer(std::string_view text, const DeltaCallback& cb);

    std::string open_tag_;
    std::string close_tag_;
    bool trim_leading_ws_after_close_ = true;

    State state_ = State::Outside;
    bool saw_thinking_ = false;
    bool pending_trim_after_close_ = false;
    std::string pending_;
    std::string thinking_text_;
    std::string answer_text_;
};

}  // namespace edgellm
```

### `src/thinking_splitter.cpp`

```cpp
#include "thinking_splitter.hpp"

#include <algorithm>
#include <utility>

namespace edgellm {

ThinkingSplitter::ThinkingSplitter(std::string open_tag,
                                   std::string close_tag,
                                   bool start_in_thinking,
                                   bool trim_leading_ws_after_close)
    : open_tag_(std::move(open_tag)),
      close_tag_(std::move(close_tag)),
      trim_leading_ws_after_close_(trim_leading_ws_after_close) {
    reset(start_in_thinking);
}

void ThinkingSplitter::reset(bool start_in_thinking) {
    state_ = start_in_thinking ? State::InsideThinking : State::Outside;
    saw_thinking_ = start_in_thinking;
    pending_trim_after_close_ = false;
    pending_.clear();
    thinking_text_.clear();
    answer_text_.clear();
}

size_t ThinkingSplitter::longest_suffix_prefix_match(std::string_view buf,
                                                     std::string_view tag) {
    if (buf.empty() || tag.size() <= 1) {
        return 0;
    }
    const size_t max_k = std::min(buf.size(), tag.size() - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) {
            return k;
        }
        if (k == 1) {
            break;
        }
    }
    return 0;
}

void ThinkingSplitter::emit_thinking(std::string_view text, const DeltaCallback& cb) {
    if (text.empty()) {
        return;
    }
    thinking_text_.append(text.data(), text.size());
    if (cb) {
        cb(text);
    }
}

void ThinkingSplitter::emit_answer(std::string_view text, const DeltaCallback& cb) {
    if (text.empty()) {
        return;
    }
    if (pending_trim_after_close_) {
        size_t first = 0;
        while (first < text.size() &&
               (text[first] == ' ' || text[first] == '\t' ||
                text[first] == '\r' || text[first] == '\n')) {
            ++first;
        }
        if (first == text.size()) {
            return;
        }
        text.remove_prefix(first);
        pending_trim_after_close_ = false;
    }
    answer_text_.append(text.data(), text.size());
    if (cb) {
        cb(text);
    }
}

void ThinkingSplitter::feed(std::string_view chunk,
                            const DeltaCallback& on_thinking,
                            const DeltaCallback& on_answer) {
    if (chunk.empty()) {
        return;
    }
    pending_.append(chunk.data(), chunk.size());

    while (!pending_.empty()) {
        if (state_ == State::Outside) {
            if (open_tag_.empty()) {
                emit_answer(pending_, on_answer);
                pending_.clear();
                break;
            }
            const size_t pos = pending_.find(open_tag_);
            if (pos != std::string::npos) {
                emit_answer(std::string_view(pending_.data(), pos), on_answer);
                pending_.erase(0, pos + open_tag_.size());
                state_ = State::InsideThinking;
                saw_thinking_ = true;
                continue;
            }
            const size_t keep = longest_suffix_prefix_match(pending_, open_tag_);
            const size_t emit_len = pending_.size() - keep;
            if (emit_len > 0) {
                emit_answer(std::string_view(pending_.data(), emit_len), on_answer);
                pending_.erase(0, emit_len);
            }
            break;
        }

        if (state_ == State::InsideThinking) {
            if (close_tag_.empty()) {
                emit_thinking(pending_, on_thinking);
                pending_.clear();
                break;
            }
            const size_t pos = pending_.find(close_tag_);
            if (pos != std::string::npos) {
                emit_thinking(std::string_view(pending_.data(), pos), on_thinking);
                pending_.erase(0, pos + close_tag_.size());
                state_ = State::AfterThinking;
                pending_trim_after_close_ = trim_leading_ws_after_close_;
                continue;
            }
            const size_t keep = longest_suffix_prefix_match(pending_, close_tag_);
            const size_t emit_len = pending_.size() - keep;
            if (emit_len > 0) {
                emit_thinking(std::string_view(pending_.data(), emit_len), on_thinking);
                pending_.erase(0, emit_len);
            }
            break;
        }

        // State::AfterThinking
        emit_answer(pending_, on_answer);
        pending_.clear();
        break;
    }
}

void ThinkingSplitter::finish(const DeltaCallback& on_thinking,
                              const DeltaCallback& on_answer) {
    if (pending_.empty()) {
        return;
    }
    if (state_ == State::InsideThinking) {
        emit_thinking(pending_, on_thinking);
    } else {
        emit_answer(pending_, on_answer);
    }
    pending_.clear();
}

}  // namespace edgellm
```

---

## 2. `include/tool_grammar.hpp` 与 `src/tool_grammar.cpp`

本模块一次交付 4 项生产级能力：
1. **ChatML / `Qwen3.5` / `Qwen4` 模板构建器 `build_qwen_chat_prompt()`**：把固定系统前缀与动态对话尾缀物理拆分，无缝对接 `EdgeLlmEngine` 的前缀缓存；并利用 **`<think>\n\n</think>\n\n` 空块技巧** 实现确定性非思考快速响应。
2. **动态 GBNF 语法生成器 `ToolRegistry::build_gbnf_grammar()`**：根据注册的工具 Schema 自动输出 100% 合法的 `llama.cpp` GBNF 规则（兼容全版本，不依赖 `{4}` 扩展量词）。
3. **零外部依赖 RFC 8259 扁平 JSON 解析器 `parse_tool_call_json()`**：支持完整转义字符（含 `\uXXXX` 与 UTF-16 代理对转 UTF-8）、严格类型校验与未知顶层字段拒绝。
4. **4 个工业电力/边缘网关真实风格工具**：`query_device_telemetry`、`set_fan_speed`、`toggle_relay`、`get_alarm_summary`，带参数边界校验（如风扇占空比 `[0, 100]`、告警上限 `[1, 20]`）。

### `include/tool_grammar.hpp`

```cpp
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace edgellm {

enum class ParamType {
    String,
    Integer,
    Number,
    Boolean,
    EnumString,
};

struct ToolParamSpec {
    std::string name;
    ParamType type = ParamType::String;
    std::string description;
    bool required = true;
    std::vector<std::string> enum_values;
    int64_t min_int = 0;
    int64_t max_int = 0;
    bool has_int_range = false;
};

struct ToolCall {
    std::string name;
    std::map<std::string, std::string> args;

    bool has(const std::string& key) const { return args.find(key) != args.end(); }
    std::string get_string(const std::string& key, const std::string& fallback = "") const;
    bool get_int(const std::string& key, int64_t& out) const;
    bool get_double(const std::string& key, double& out) const;
    bool get_bool(const std::string& key, bool& out) const;
};

struct ToolExecResult {
    bool ok = false;
    std::string tool_name;
    std::string json_payload;
    std::string message;
};

using ToolHandler = std::function<ToolExecResult(const ToolCall& call)>;

struct ToolSpec {
    std::string name;
    std::string description;
    std::vector<ToolParamSpec> params;
    ToolHandler handler;
};

class ToolRegistry {
public:
    void register_tool(ToolSpec spec);
    const std::vector<ToolSpec>& tools() const noexcept { return tools_; }

    // 生成供 System Prompt 注入的工具说明书
    std::string build_tools_system_prompt() const;

    // 生成严格锁死 JSON 格式与枚举值的 llama.cpp GBNF 语法
    std::string build_gbnf_grammar() const;

    // 零依赖严格解析 {"tool":"...","arguments":{...}}
    static bool parse_tool_call_json(const std::string& json_text,
                                     ToolCall& out,
                                     std::string* err_out = nullptr);

    // 校验必填参数、类型与整数上下界后调度执行
    ToolExecResult dispatch(const ToolCall& call) const;

private:
    std::vector<ToolSpec> tools_;
};

// 内置 4 个变电站/边缘网关设备控制示例工具
ToolRegistry make_industrial_gateway_registry();

struct ChatMessage {
    std::string role;
    std::string content;
};

struct PromptParts {
    std::string prefix;             // 固定 System Prompt 前缀（用于 PrefixStateCache）
    std::string suffix;             // 历史对话 + 本轮 User + assistant 引导尾缀
    bool starts_in_thinking = false;
};

// 构建 Qwen3.5 / Qwen4 ChatML 提示词（enable_thinking=false 时注入空 <think>\n\n</think>\n\n）
PromptParts build_qwen_chat_prompt(const std::string& system_prompt,
                                   const std::vector<ChatMessage>& history,
                                   const std::string& user_message,
                                   bool enable_thinking);

}  // namespace edgellm
```

### `src/tool_grammar.cpp`

```cpp
#include "tool_grammar.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <utility>

namespace edgellm {
namespace {

// 把普通字符串转义为 JSON 字符串内部内容（不含外层双引号）
std::string escape_json_inner(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c);
                    out += oss.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// 把 JSON 字面量（如 "set_fan_speed"）包装为 GBNF 双引号字面量表达式
std::string gbnf_json_string_literal(const std::string& value) {
    const std::string json_lit = "\"" + escape_json_inner(value) + "\"";
    std::string out;
    out.reserve(json_lit.size() + 8);
    out.push_back('"');
    for (char c : json_lit) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

const char* param_type_label(ParamType t) {
    switch (t) {
        case ParamType::String:     return "string";
        case ParamType::Integer:    return "integer";
        case ParamType::Number:     return "number";
        case ParamType::Boolean:    return "boolean";
        case ParamType::EnumString: return "enum_string";
    }
    return "string";
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& s) : s_(s) {}

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool consume(char ch) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool at_end() {
        skip_ws();
        return pos_ == s_.size();
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint32_t>(10 + (c - 'a'));
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint32_t>(10 + (c - 'A'));
            } else {
                return false;
            }
        }
        out = val;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            if (err) *err = "期望 JSON 字符串起始双引号，位置=" + std::to_string(pos_);
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                if (err) *err = "JSON 字符串包含未转义控制字符";
                return false;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    if (err) *err = "JSON 转义序列被截断";
                    return false;
                }
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            if (err) *err = "非法 \\uXXXX 转义";
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                                    if (err) *err = "非法 UTF-16 低位代理对";
                                    return false;
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            } else {
                                if (err) *err = "孤立 UTF-16 高位代理项";
                                return false;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        if (err) *err = std::string("不支持的转义字符: \\") + esc;
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "JSON 字符串未闭合";
        return false;
    }

    bool parse_scalar_as_string(std::string& out, std::string* err) {
        skip_ws();
        if (pos_ >= s_.size()) {
            if (err) *err = "意外抵达 JSON 末尾";
            return false;
        }
        const char c = s_[pos_];
        if (c == '"') {
            return parse_string(out, err);
        }
        if (s_.compare(pos_, 4, "true") == 0) {
            out = "true";
            pos_ += 4;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            out = "false";
            pos_ += 5;
            return true;
        }
        if (s_.compare(pos_, 4, "null") == 0) {
            out = "null";
            pos_ += 4;
            return true;
        }
        // 数字字面量
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            if (err) *err = "非法 JSON 值，位置=" + std::to_string(start);
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                if (err) *err = "小数点后缺少数字";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                if (err) *err = "指数部分缺少数字";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        out = s_.substr(start, pos_ - start);
        return true;
    }

    size_t pos() const noexcept { return pos_; }

private:
    const std::string& s_;
    size_t pos_ = 0;
};

}  // namespace

std::string ToolCall::get_string(const std::string& key, const std::string& fallback) const {
    auto it = args.find(key);
    return (it != args.end()) ? it->second : fallback;
}

bool ToolCall::get_int(const std::string& key, int64_t& out) const {
    auto it = args.find(key);
    if (it == args.end() || it->second.empty()) return false;
    char* endp = nullptr;
    const long long v = std::strtoll(it->second.c_str(), &endp, 10);
    if (endp == it->second.c_str() || *endp != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool ToolCall::get_double(const std::string& key, double& out) const {
    auto it = args.find(key);
    if (it == args.end() || it->second.empty()) return false;
    char* endp = nullptr;
    const double v = std::strtod(it->second.c_str(), &endp);
    if (endp == it->second.c_str() || *endp != '\0') return false;
    out = v;
    return true;
}

bool ToolCall::get_bool(const std::string& key, bool& out) const {
    auto it = args.find(key);
    if (it == args.end()) return false;
    if (it->second == "true") {
        out = true;
        return true;
    }
    if (it->second == "false") {
        out = false;
        return true;
    }
    return false;
}

void ToolRegistry::register_tool(ToolSpec spec) {
    tools_.push_back(std::move(spec));
}

std::string ToolRegistry::build_tools_system_prompt() const {
    std::ostringstream oss;
    oss << "你是变电站边缘智能网关控制代理。你只能通过输出一个严格合法的 JSON 对象调用工具，"
        << "格式为 {\"tool\":\"<工具名>\",\"arguments\":{...}}，禁止输出多余解释文本。\n"
        << "可用工具列表：\n";
    for (const auto& tool : tools_) {
        oss << "- " << tool.name << ": " << tool.description << "\n  参数:\n";
        for (const auto& p : tool.params) {
            oss << "    * " << p.name << " (" << param_type_label(p.type);
            if (p.type == ParamType::EnumString && !p.enum_values.empty()) {
                oss << ": ";
                for (size_t i = 0; i < p.enum_values.size(); ++i) {
                    if (i > 0) oss << "|";
                    oss << p.enum_values[i];
                }
            }
            if (p.has_int_range) {
                oss << ", 范围 [" << p.min_int << ", " << p.max_int << "]";
            }
            oss << "): " << p.description << "\n";
        }
    }
    return oss.str();
}

std::string ToolRegistry::build_gbnf_grammar() const {
    if (tools_.empty()) {
        return "root ::= \"{}\"\n";
    }

    std::ostringstream rules;
    std::ostringstream extra_rules;

    rules << "root ::= \"{\" ws \"\\\"tool\\\"\" ws \":\" ws tool-union ws \"}\" ws\n";
    rules << "tool-union ::= ";
    for (size_t i = 0; i < tools_.size(); ++i) {
        if (i > 0) rules << " | ";
        rules << "tool-" << i;
    }
    rules << "\n";

    for (size_t i = 0; i < tools_.size(); ++i) {
        const auto& t = tools_[i];
        rules << "tool-" << i << " ::= " << gbnf_json_string_literal(t.name)
              << " ws \",\" ws \"\\\"arguments\\\"\" ws \":\" ws \"{\" ws ";
        for (size_t j = 0; j < t.params.size(); ++j) {
            if (j > 0) rules << " ws \",\" ws ";
            const auto& p = t.params[j];
            rules << gbnf_json_string_literal(p.name) << " ws \":\" ws ";
            switch (p.type) {
                case ParamType::String:
                    rules << "string";
                    break;
                case ParamType::Integer:
                    rules << "integer";
                    break;
                case ParamType::Number:
                    rules << "number";
                    break;
                case ParamType::Boolean:
                    rules << "boolean";
                    break;
                case ParamType::EnumString: {
                    const std::string enum_rule =
                        "tool-" + std::to_string(i) + "-arg-" + std::to_string(j) + "-enum";
                    rules << enum_rule;
                    extra_rules << enum_rule << " ::= ";
                    for (size_t k = 0; k < p.enum_values.size(); ++k) {
                        if (k > 0) extra_rules << " | ";
                        extra_rules << gbnf_json_string_literal(p.enum_values[k]);
                    }
                    extra_rules << "\n";
                    break;
                }
            }
        }
        rules << " ws \"}\"\n";
    }

    rules << extra_rules.str();
    rules << "ws ::= ([ \\t\\n\\r])*\n";
    rules << "string ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" "
             "([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* \"\\\"\"\n";
    rules << "integer ::= \"-\"? (\"0\" | [1-9] [0-9]*)\n";
    rules << "number ::= integer (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n";
    rules << "boolean ::= \"true\" | \"false\"\n";
    return rules.str();
}

bool ToolRegistry::parse_tool_call_json(const std::string& json_text,
                                        ToolCall& out,
                                        std::string* err_out) {
    out = ToolCall{};
    MiniJsonParser p(json_text);

    if (!p.consume('{')) {
        if (err_out) *err_out = "顶层必须以 '{' 开头";
        return false;
    }

    bool got_tool = false;
    bool got_args = false;

    p.skip_ws();
    if (p.consume('}')) {
        if (err_out) *err_out = "JSON 对象为空，缺少 tool 与 arguments 字段";
        return false;
    }

    while (true) {
        std::string key;
        if (!p.parse_string(key, err_out)) return false;
        if (!p.consume(':')) {
            if (err_out) *err_out = "键 '" + key + "' 后缺少 ':'";
            return false;
        }
        if (key == "tool") {
            if (!p.parse_string(out.name, err_out)) return false;
            got_tool = true;
        } else if (key == "arguments") {
            if (!p.consume('{')) {
                if (err_out) *err_out = "arguments 必须是 JSON 对象";
                return false;
            }
            if (!p.consume('}')) {
                while (true) {
                    std::string ak;
                    std::string av;
                    if (!p.parse_string(ak, err_out)) return false;
                    if (!p.consume(':')) {
                        if (err_out) *err_out = "参数 '" + ak + "' 后缺少 ':'";
                        return false;
                    }
                    if (!p.parse_scalar_as_string(av, err_out)) return false;
                    out.args[ak] = av;
                    if (p.consume('}')) break;
                    if (!p.consume(',')) {
                        if (err_out) *err_out = "arguments 对象内缺少 ',' 或 '}'";
                        return false;
                    }
                }
            }
            got_args = true;
        } else {
            if (err_out) *err_out = "不允许的未知顶层字段: " + key;
            return false;
        }

        if (p.consume('}')) break;
        if (!p.consume(',')) {
            if (err_out) *err_out = "顶层对象缺少 ',' 或 '}'";
            return false;
        }
    }

    if (!p.at_end()) {
        if (err_out) *err_out = "JSON 末尾存在多余非法字符，位置=" + std::to_string(p.pos());
        return false;
    }
    if (!got_tool || out.name.empty() || !got_args) {
        if (err_out) *err_out = "缺少必填字段 'tool' 或 'arguments'";
        return false;
    }
    return true;
}

ToolExecResult ToolRegistry::dispatch(const ToolCall& call) const {
    for (const auto& spec : tools_) {
        if (spec.name != call.name) {
            continue;
        }
        // 参数完整性、类型与工业安全范围校验
        for (const auto& p : spec.params) {
            if (p.required && !call.has(p.name)) {
                return {false, call.name, "{}", "缺少必填参数: " + p.name};
            }
            if (!call.has(p.name)) continue;

            if (p.type == ParamType::Integer) {
                int64_t val = 0;
                if (!call.get_int(p.name, val)) {
                    return {false, call.name, "{}", "参数必须为整数: " + p.name};
                }
                if (p.has_int_range && (val < p.min_int || val > p.max_int)) {
                    std::ostringstream oss;
                    oss << "参数 " << p.name << "=" << val
                        << " 超出安全范围 [" << p.min_int << ", " << p.max_int << "]";
                    return {false, call.name, "{}", oss.str()};
                }
            } else if (p.type == ParamType::Number) {
                double d = 0.0;
                if (!call.get_double(p.name, d)) {
                    return {false, call.name, "{}", "参数必须为数值: " + p.name};
                }
            } else if (p.type == ParamType::Boolean) {
                bool b = false;
                if (!call.get_bool(p.name, b)) {
                    return {false, call.name, "{}", "参数必须为布尔值: " + p.name};
                }
            } else if (p.type == ParamType::EnumString) {
                const std::string v = call.get_string(p.name);
                bool ok = false;
                for (const auto& allowed : p.enum_values) {
                    if (v == allowed) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) {
                    return {false, call.name, "{}", "参数 " + p.name + " 取值不在白名单: " + v};
                }
            }
        }
        return spec.handler ? spec.handler(call)
                            : ToolExecResult{false, call.name, "{}", "工具未绑定执行器"};
    }
    return {false, call.name, "{}", "未注册的工具: " + call.name};
}

ToolRegistry make_industrial_gateway_registry() {
    ToolRegistry reg;

    // 1. 查询遥测点位
    reg.register_tool(ToolSpec{
        "query_device_telemetry",
        "查询变电站或配电终端的实时遥测值（电压、电流、温度、功率）",
        {
            {"device_id", ParamType::String, "设备编号，例如 bay-01 或 xfmr-1", true, {}, 0, 0, false},
            {"metric", ParamType::EnumString, "待查询物理量", true,
             {"voltage_kv", "current_a", "temperature_c", "power_kw"}, 0, 0, false},
        },
        [](const ToolCall& c) -> ToolExecResult {
            const std::string dev = c.get_string("device_id");
            const std::string metric = c.get_string("metric");
            std::string val = "0.0";
            std::string unit;
            if (metric == "voltage_kv")         { val = "110.4"; unit = "kV"; }
            else if (metric == "current_a")     { val = "238.6"; unit = "A"; }
            else if (metric == "temperature_c") { val = "68.2";  unit = "C"; }
            else if (metric == "power_kw")      { val = "4560.5"; unit = "kW"; }
            std::ostringstream js;
            js << "{\"device_id\":\"" << escape_json_inner(dev)
               << "\",\"metric\":\"" << metric
               << "\",\"value\":" << val
               << ",\"unit\":\"" << unit << "\",\"quality\":\"GOOD\"}";
            return {true, c.name, js.str(),
                    "遥测查询成功: " + dev + "." + metric + " = " + val + " " + unit};
        }});

    // 2. 调节散热风扇 PWM 占空比
    reg.register_tool(ToolSpec{
        "set_fan_speed",
        "调节屏柜或边缘计算盒散热风扇占空比（0~100%）",
        {
            {"cabinet_id", ParamType::String, "屏柜或机箱编号，例如 cab-a2", true, {}, 0, 0, false},
            {"duty_pct", ParamType::Integer, "目标风扇占空比百分比", true, {}, 0, 100, true},
        },
        [](const ToolCall& c) -> ToolExecResult {
            const std::string cab = c.get_string("cabinet_id");
            int64_t duty = 0;
            c.get_int("duty_pct", duty);
            std::ostringstream js;
            js << "{\"cabinet_id\":\"" << escape_json_inner(cab)
               << "\",\"applied_duty_pct\":" << duty << ",\"status\":\"ACK\"}";
            return {true, c.name, js.str(),
                    "已下发 PWM 调速指令: " + cab + " -> " + std::to_string(duty) + "%"};
        }});

    // 3. 继电器遥控分合闸
    reg.register_tool(ToolSpec{
        "toggle_relay",
        "执行辅助继电器分闸(open)或合闸(close)遥控操作",
        {
            {"relay_id", ParamType::String, "继电器通道编号，例如 relay-03", true, {}, 0, 0, false},
            {"target_state", ParamType::EnumString, "目标开关状态", true,
             {"open", "close"}, 0, 0, false},
        },
        [](const ToolCall& c) -> ToolExecResult {
            const std::string rid = c.get_string("relay_id");
            const std::string st = c.get_string("target_state");
            std::ostringstream js;
            js << "{\"relay_id\":\"" << escape_json_inner(rid)
               << "\",\"state\":\"" << st << "\",\"interlock_ok\":true}";
            return {true, c.name, js.str(),
                    "继电器遥控已确认（模拟 IEC104 双点返校）: " + rid + " -> " + st};
        }});

    // 4. 站点告警汇总
    reg.register_tool(ToolSpec{
        "get_alarm_summary",
        "按严重级别获取指定站点的最新告警汇总记录",
        {
            {"station_id", ParamType::String, "变电站编号，例如 sub-220kv-01", true, {}, 0, 0, false},
            {"severity", ParamType::EnumString, "告警级别过滤", true,
             {"all", "info", "warning", "critical"}, 0, 0, false},
            {"max_items", ParamType::Integer, "最多返回条数", true, {}, 1, 20, true},
        },
        [](const ToolCall& c) -> ToolExecResult {
            const std::string sid = c.get_string("station_id");
            const std::string sev = c.get_string("severity");
            int64_t limit = 5;
            c.get_int("max_items", limit);
            std::ostringstream js;
            js << "{\"station_id\":\"" << escape_json_inner(sid)
               << "\",\"severity\":\"" << sev
               << "\",\"returned\":" << std::min<int64_t>(limit, 2)
               << ",\"items\":[\"主变#1 油温越限预警(68.2C)\",\"2号屏柜风扇转速偏低\"]}";
            return {true, c.name, js.str(),
                    "已检索站点 " + sid + " [" + sev + "] 最新告警（上限 " +
                        std::to_string(limit) + " 条）"};
        }});

    return reg;
}

PromptParts build_qwen_chat_prompt(const std::string& system_prompt,
                                   const std::vector<ChatMessage>& history,
                                   const std::string& user_message,
                                   bool enable_thinking) {
    PromptParts parts;
    parts.prefix = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";

    std::ostringstream suf;
    for (const auto& msg : history) {
        suf << "<|im_start|>" << msg.role << "\n" << msg.content << "<|im_end|>\n";
    }
    suf << "<|im_start|>user\n" << user_message << "<|im_end|>\n<|im_start|>assistant\n";

    if (enable_thinking) {
        // 显式开启思考块：ThinkingSplitter 初始状态置为 InsideThinking
        suf << "<think>\n";
        parts.starts_in_thinking = true;
    } else {
        // Qwen3.5 / Qwen4 非思考模式空块技巧：直接闭合 <think>，跳过 CoT Token 开销
        suf << "<think>\n\n</think>\n\n";
        parts.starts_in_thinking = false;
    }
    parts.suffix = suf.str();
    return parts;
}

}  // namespace edgellm
```

::: tip 工业级安全防线：GBNF + 代码层双重校验缺一不可
- **GBNF** 能保证输出一定是合法 JSON、字段名不错、枚举值在集合内；
- **代码层 `dispatch()`** 进一步把关 **业务范围**（例如 `duty_pct` 绝不能是 `500` 或 `-10`），并对重要操作（如 `toggle_relay`）预留联锁检查 (`interlock_ok`)。
- 在真实电力/工业现场，建议对分合闸类指令再叠一层 **人工确认或 IEC 104 SBO（选择-返校-执行）状态机**，绝对不要让模型直接跳过安全联锁驱动强电执行机构！
:::

::: info `ThinkingSplitter` 快速自检用例思路
如果你写一个 20 行测试验证切分边界，推荐构造如下碎片输入数组：`{"<t", "hi", "nk>", "先检查", "温度</t", "hink>", "\n\n结论：", "正常"}`。经过 `feed()` + `finish()` 后，断言 `thinking_text() == "先检查温度"` 且 `answer_text() == "结论：正常"`。
:::

现在全部核心引擎与控制模块已经 100% 完工！进入最后一站：**[Step 4：CLI 流式终端、TTFT/TPS 自动化压测、CMake 构建与 STAR 简历模板 →](/projects/edgellm-runtime/step4-bench-server-and-build)**。

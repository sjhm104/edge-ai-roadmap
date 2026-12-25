---
title: Step 4 · Thinking 流式分离、GBNF 工具调用与 0x68/CRC16 工业网关
description: 零省略完整实现：跨 Token 边界安全的 ThinkingSplitter、动态 GBNF 工具注册表与 RFC 8259 解析器、0x68/CRC16-Modbus 工业二进制规约封装（含 TCP 超时重传与 ACK/NACK），以及模拟变电站主站 mock_scada_station.py。
---

# Step 4：Thinking 流式分离、GBNF 工具调用与 `0x68`/CRC16 工业网关

这一步把大模型输出真正接入**工业电力/自动化通信协议栈**：
`Qwen4 / 用户指令` → `ThinkingSplitter` 无损切分 `<think>` → `ToolRegistry` + GBNF 强约束 JSON & 安全边界校验 → **`0x68` 二进制规约组帧 + CRC16-Modbus** → **TCP 下发 + ACK/NACK 解析 + 超时重传**。

本 Step 交付 **7 个零省略文件**：
`include/thinking_splitter.hpp`、`src/thinking_splitter.cpp`、`include/tool_grammar.hpp`、`src/tool_grammar.cpp`、`include/proto_0x68.hpp`、`src/proto_0x68.cpp`、`tools/mock_scada_station.py`。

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
    if (buf.empty() || tag.size() <= 1) return 0;
    const size_t max_k = std::min(buf.size(), tag.size() - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) return k;
        if (k == 1) break;
    }
    return 0;
}

void ThinkingSplitter::emit_thinking(std::string_view text, const DeltaCallback& cb) {
    if (text.empty()) return;
    thinking_text_.append(text.data(), text.size());
    if (cb) cb(text);
}

void ThinkingSplitter::emit_answer(std::string_view text, const DeltaCallback& cb) {
    if (text.empty()) return;
    if (pending_trim_after_close_) {
        size_t first = 0;
        while (first < text.size() &&
               (text[first] == ' ' || text[first] == '\t' ||
                text[first] == '\r' || text[first] == '\n')) {
            ++first;
        }
        if (first == text.size()) return;
        text.remove_prefix(first);
        pending_trim_after_close_ = false;
    }
    answer_text_.append(text.data(), text.size());
    if (cb) cb(text);
}

void ThinkingSplitter::feed(std::string_view chunk,
                            const DeltaCallback& on_thinking,
                            const DeltaCallback& on_answer) {
    if (chunk.empty()) return;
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

        emit_answer(pending_, on_answer);
        pending_.clear();
        break;
    }
}

void ThinkingSplitter::finish(const DeltaCallback& on_thinking,
                              const DeltaCallback& on_answer) {
    if (pending_.empty()) return;
    if (state_ == State::InsideThinking) emit_thinking(pending_, on_thinking);
    else emit_answer(pending_, on_answer);
    pending_.clear();
}

}  // namespace edgellm
```

---

## 2. `include/tool_grammar.hpp` 与 `src/tool_grammar.cpp`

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

    std::string build_tools_system_prompt() const;
    std::string build_gbnf_grammar() const;

    static bool parse_tool_call_json(const std::string& json_text,
                                     ToolCall& out,
                                     std::string* err_out = nullptr);

    ToolExecResult dispatch(const ToolCall& call) const;

private:
    std::vector<ToolSpec> tools_;
};

ToolRegistry make_industrial_gateway_registry();

struct ChatMessage {
    std::string role;
    std::string content;
};

struct PromptParts {
    std::string prefix;
    std::string suffix;
    bool starts_in_thinking = false;
};

// 构建 Qwen4 ChatML 提示词（enable_thinking=false 时注入空 <think>\n\n</think>\n\n）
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

std::string gbnf_json_string_literal(const std::string& value) {
    const std::string json_lit = "\"" + escape_json_inner(value) + "\"";
    std::string out;
    out.reserve(json_lit.size() + 8);
    out.push_back('"');
    for (char c : json_lit) {
        if (c == '\\' || c == '"') out.push_back('\\');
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
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + (c - 'A'));
            else return false;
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
            if (c == '"') return true;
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
        if (s_[pos_] == '"') return parse_string(out, err);
        if (s_.compare(pos_, 4, "true") == 0)  { out = "true";  pos_ += 4; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { out = "false"; pos_ += 5; return true; }
        if (s_.compare(pos_, 4, "null") == 0)  { out = "null";  pos_ += 4; return true; }

        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            if (err) *err = "非法 JSON 值，位置=" + std::to_string(start);
            return false;
        }
        if (s_[pos_] == '0') ++pos_;
        else while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                if (err) *err = "小数点后缺少数字";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                if (err) *err = "指数部分缺少数字";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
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
    if (it->second == "true") { out = true; return true; }
    if (it->second == "false") { out = false; return true; }
    return false;
}

void ToolRegistry::register_tool(ToolSpec spec) { tools_.push_back(std::move(spec)); }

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
    if (tools_.empty()) return "root ::= \"{}\"\n";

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
                case ParamType::String:  rules << "string";  break;
                case ParamType::Integer: rules << "integer"; break;
                case ParamType::Number:  rules << "number";  break;
                case ParamType::Boolean: rules << "boolean"; break;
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
        if (err_out) *err_out = "JSON 对象为空";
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
                    std::string ak, av;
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
        if (err_out) *err_out = "JSON 末尾存在多余字符，位置=" + std::to_string(p.pos());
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
        if (spec.name != call.name) continue;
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
                if (std::find(p.enum_values.begin(), p.enum_values.end(), v) == p.enum_values.end()) {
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
            std::string val = "0.0", unit;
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
                    "已生成 PWM 调速指令: " + cab + " -> " + std::to_string(duty) + "%"};
        }});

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
                    "继电器遥控已确认（模拟 SBO 返校）: " + rid + " -> " + st};
        }});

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
                    "已检索站点 " + sid + " [" + sev + "] 最新告警"};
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
        suf << "<think>\n";
        parts.starts_in_thinking = true;
    } else {
        // Qwen4 非思考模式空块技巧：直接闭合 <think>，跳过 CoT Token 开销
        suf << "<think>\n\n</think>\n\n";
        parts.starts_in_thinking = false;
    }
    parts.suffix = suf.str();
    return parts;
}

}  // namespace edgellm
```

---

## 3. 新增工业规约层：`include/proto_0x68.hpp` 与 `src/proto_0x68.cpp`

帧格式设计（**经典电力 `0x68` 起始字节 + 大端长度 + 指令码 + Payload + 小端 CRC16-Modbus**）：

```text
+---------+------------+----------+---------------------+----------------+
|  0x68   |  LEN (2B)  | CMD (1B) |   PAYLOAD (N bytes) |  CRC16 (2B LE) |
|  1 byte |  Big-End   |  1 byte  |    UTF-8 JSON       |  Modbus-RTU    |
+---------+------------+----------+---------------------+----------------+
                      <----- CRC16 覆盖范围: [CMD..PAYLOAD] ------------>
                      其中 LEN = 1 (CMD) + N (PAYLOAD)
```

### `include/proto_0x68.hpp`

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgellm {

constexpr uint8_t kProtoStartByte = 0x68;
constexpr size_t kProtoMaxPayload = 4096;

enum class ProtoCmd : uint8_t {
    TelemetryQuery = 0x01,
    SetFanSpeed    = 0x02,
    ToggleRelay    = 0x03,
    AlarmSummary   = 0x04,
    Ack            = 0x80,
    Nack           = 0x81,
    Unknown        = 0xFF,
};

struct ProtoFrame {
    ProtoCmd cmd = ProtoCmd::Unknown;
    std::vector<uint8_t> payload;
};

struct ProtoClientConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 19068;
    int timeout_ms = 1200;
    int max_retries = 3;
};

struct ProtoSendResult {
    bool ok = false;
    bool got_ack = false;
    int attempts = 0;
    ProtoFrame response;
    std::string error;
};

// 标准 CRC16-Modbus（初始值 0xFFFF，多项式 0xA001）
uint16_t crc16_modbus(const uint8_t* data, size_t len) noexcept;

// 工具名 -> 工业指令码映射
ProtoCmd tool_name_to_cmd(const std::string& tool_name) noexcept;

// 组帧：0x68 | LEN(2B BE) | CMD(1B) | PAYLOAD | CRC16(2B LE)
std::vector<uint8_t> encode_frame_0x68(ProtoCmd cmd, const std::string& payload_json);

// 解帧：校验起始符、长度与 CRC16-Modbus（返回 consumed 字节数便于粘包/半包处理）
bool decode_frame_0x68(const uint8_t* buf,
                       size_t len,
                       ProtoFrame& out,
                       size_t* consumed_out = nullptr,
                       std::string* err_out = nullptr);

// 字节流转可读十六进制字符串（如 "68 00 1A 02 ..."）
std::string frame_to_hex(const std::vector<uint8_t>& bytes);

// 通过 TCP/回环发送 0x68 帧，支持 ACK/NACK 解析与超时重传（Linux/macOS POSIX Socket）
ProtoSendResult send_frame_with_retry(const ProtoClientConfig& cfg,
                                      ProtoCmd cmd,
                                      const std::string& payload_json);

}  // namespace edgellm
```

### `src/proto_0x68.cpp`

```cpp
#include "proto_0x68.hpp"

#include <cstring>
#include <iomanip>
#include <sstream>

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define EDGELLM_POSIX_SOCKET 1
#else
#define EDGELLM_POSIX_SOCKET 0
#endif

namespace edgellm {

uint16_t crc16_modbus(const uint8_t* data, size_t len) noexcept {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            if ((crc & 0x0001u) != 0u) {
                crc = static_cast<uint16_t>((crc >> 1) ^ 0xA001u);
            } else {
                crc = static_cast<uint16_t>(crc >> 1);
            }
        }
    }
    return crc;
}

ProtoCmd tool_name_to_cmd(const std::string& tool_name) noexcept {
    if (tool_name == "query_device_telemetry") return ProtoCmd::TelemetryQuery;
    if (tool_name == "set_fan_speed")          return ProtoCmd::SetFanSpeed;
    if (tool_name == "toggle_relay")           return ProtoCmd::ToggleRelay;
    if (tool_name == "get_alarm_summary")      return ProtoCmd::AlarmSummary;
    return ProtoCmd::Unknown;
}

std::vector<uint8_t> encode_frame_0x68(ProtoCmd cmd, const std::string& payload_json) {
    const size_t body_len = 1 + payload_json.size();
    std::vector<uint8_t> frame;
    frame.reserve(1 + 2 + body_len + 2);

    frame.push_back(kProtoStartByte);
    frame.push_back(static_cast<uint8_t>((body_len >> 8) & 0xFFu));
    frame.push_back(static_cast<uint8_t>(body_len & 0xFFu));
    frame.push_back(static_cast<uint8_t>(cmd));
    for (char ch : payload_json) {
        frame.push_back(static_cast<uint8_t>(ch));
    }

    const uint16_t crc = crc16_modbus(frame.data() + 3, body_len);
    frame.push_back(static_cast<uint8_t>(crc & 0xFFu));         // CRC LSB
    frame.push_back(static_cast<uint8_t>((crc >> 8) & 0xFFu));  // CRC MSB
    return frame;
}

bool decode_frame_0x68(const uint8_t* buf,
                       size_t len,
                       ProtoFrame& out,
                       size_t* consumed_out,
                       std::string* err_out) {
    if (consumed_out) *consumed_out = 0;
    if (buf == nullptr || len < 6) {
        if (err_out) *err_out = "帧长度不足（最小 6 字节）";
        return false;
    }
    if (buf[0] != kProtoStartByte) {
        if (err_out) *err_out = "起始字节不是 0x68";
        return false;
    }

    const size_t body_len = (static_cast<size_t>(buf[1]) << 8) | static_cast<size_t>(buf[2]);
    if (body_len == 0 || body_len - 1 > kProtoMaxPayload) {
        if (err_out) *err_out = "帧长度字段越界";
        return false;
    }
    const size_t total_len = 1 + 2 + body_len + 2;
    if (len < total_len) {
        if (err_out) *err_out = "半包：等待更多字节";
        return false;
    }

    const uint16_t calc_crc = crc16_modbus(buf + 3, body_len);
    const uint16_t recv_crc =
        static_cast<uint16_t>(buf[3 + body_len]) |
        static_cast<uint16_t>(static_cast<uint16_t>(buf[4 + body_len]) << 8);
    if (calc_crc != recv_crc) {
        if (err_out) *err_out = "CRC16-Modbus 校验失败";
        return false;
    }

    out.cmd = static_cast<ProtoCmd>(buf[3]);
    out.payload.assign(buf + 4, buf + 3 + body_len);
    if (consumed_out) *consumed_out = total_len;
    return true;
}

std::string frame_to_hex(const std::vector<uint8_t>& bytes) {
    std::ostringstream oss;
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
            << static_cast<int>(bytes[i]);
    }
    return oss.str();
}

#if EDGELLM_POSIX_SOCKET
namespace {

int connect_tcp_with_timeout(const std::string& host, uint16_t port, int timeout_ms) {
    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    const std::string port_str = std::to_string(port);
    struct addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0) {
        return -1;
    }

    int fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;

        struct timeval tv {};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

bool send_all(int fd, const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

}  // namespace
#endif

ProtoSendResult send_frame_with_retry(const ProtoClientConfig& cfg,
                                      ProtoCmd cmd,
                                      const std::string& payload_json) {
    ProtoSendResult result;
#if !EDGELLM_POSIX_SOCKET
    (void)cfg;
    (void)cmd;
    (void)payload_json;
    result.error = "当前平台未启用 POSIX Socket，请在 Ubuntu/Linux/macOS 上运行 gateway 模式";
    return result;
#else
    const std::vector<uint8_t> tx = encode_frame_0x68(cmd, payload_json);
    const int max_attempts = (cfg.max_retries > 0) ? cfg.max_retries : 1;

    for (int attempt = 1; attempt <= max_attempts; ++attempt) {
        result.attempts = attempt;
        const int fd = connect_tcp_with_timeout(cfg.host, cfg.port, cfg.timeout_ms);
        if (fd < 0) {
            result.error = "TCP 连接失败: " + cfg.host + ":" + std::to_string(cfg.port);
            continue;
        }

        if (!send_all(fd, tx.data(), tx.size())) {
            close(fd);
            result.error = "TCP 发送超时或中断";
            continue;
        }

        std::vector<uint8_t> rx_buf;
        rx_buf.reserve(512);
        uint8_t tmp[512];
        bool decoded = false;

        while (rx_buf.size() < kProtoMaxPayload + 16) {
            const ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            rx_buf.insert(rx_buf.end(), tmp, tmp + n);
            size_t consumed = 0;
            std::string dec_err;
            if (decode_frame_0x68(rx_buf.data(), rx_buf.size(), result.response, &consumed, &dec_err)) {
                decoded = true;
                break;
            }
            if (dec_err != "半包：等待更多字节") {
                result.error = dec_err;
                break;
            }
        }
        close(fd);

        if (decoded) {
            result.ok = true;
            result.got_ack = (result.response.cmd == ProtoCmd::Ack);
            result.error.clear();
            return result;
        }
        if (result.error.empty()) {
            result.error = "等待 ACK 超时（准备重试）";
        }
    }
    return result;
#endif
}

}  // namespace edgellm
```

---

## 4. 模拟变电站主站：`tools/mock_scada_station.py`

新建 `edgellm-runtime-pro/tools/mock_scada_station.py`。它监听 TCP `127.0.0.1:19068`，校验 `0x68` 帧头与 CRC16-Modbus，并支持 `--drop-first` 故意丢弃首包来实测 C++ 网关的**超时重传闭环**！

```python
#!/usr/bin/env python3
"""
EdgeLLM-Runtime Pro · 模拟变电站 SCADA 主站（0x68 / CRC16-Modbus TCP 服务端）

用法示例：
  python3 tools/mock_scada_station.py --host 127.0.0.1 --port 19068
  python3 tools/mock_scada_station.py --port 19068 --drop-first 1   # 故意丢首包以验证重传
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys

START_BYTE = 0x68
CMD_ACK = 0x80
CMD_NACK = 0x81

CMD_NAMES = {
    0x01: "TELEMETRY_QUERY",
    0x02: "SET_FAN_SPEED",
    0x03: "TOGGLE_RELAY",
    0x04: "ALARM_SUMMARY",
}


def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc


def encode_frame(cmd: int, payload: bytes) -> bytes:
    body = bytes([cmd]) + payload
    header = bytes([START_BYTE]) + struct.pack(">H", len(body))
    crc = crc16_modbus(body)
    return header + body + struct.pack("<H", crc)


def decode_frame(buf: bytes):
    if len(buf) < 6:
        return None, "short"
    if buf[0] != START_BYTE:
        return None, f"bad_start=0x{buf[0]:02X}"
    body_len = struct.unpack(">H", buf[1:3])[0]
    total_len = 1 + 2 + body_len + 2
    if len(buf) < total_len:
        return None, "partial"
    body = buf[3:3 + body_len]
    recv_crc = struct.unpack("<H", buf[3 + body_len:total_len])[0]
    calc_crc = crc16_modbus(body)
    if recv_crc != calc_crc:
        return None, f"bad_crc recv=0x{recv_crc:04X} calc=0x{calc_crc:04X}"
    return (body[0], body[1:]), "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description="模拟变电站 0x68/CRC16-Modbus TCP 主站")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19068)
    parser.add_argument("--drop-first", type=int, default=0,
                        help="前 N 个请求故意静默不回 ACK（用于测试 C++ 超时重传）")
    parser.add_argument("--once", action="store_true", help="处理 1 帧 ACK 后退出")
    args = parser.parse_args()

    drop_left = args.drop_first
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.host, args.port))
        srv.listen(8)
        print(f"[scada] listening on {args.host}:{args.port} (drop_first={drop_left})", flush=True)

        while True:
            conn, addr = srv.accept()
            with conn:
                conn.settimeout(2.0)
                buf = bytearray()
                while True:
                    try:
                        chunk = conn.recv(1024)
                    except socket.timeout:
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
                    res, status = decode_frame(bytes(buf))
                    if status == "short" or status == "partial":
                        continue
                    if status != "ok":
                        print(f"[scada] {addr} NACK: {status}", flush=True)
                        err_payload = json.dumps({"status": "NACK", "reason": status}).encode("utf-8")
                        conn.sendall(encode_frame(CMD_NACK, err_payload))
                        break

                    cmd, payload = res
                    cmd_name = CMD_NAMES.get(cmd, f"CMD_0x{cmd:02X}")
                    if drop_left > 0:
                        drop_left -= 1
                        print(f"[scada] {addr} 收到 {cmd_name} -> 模拟丢包不回复 (剩余={drop_left})", flush=True)
                        break

                    text = payload.decode("utf-8", errors="replace")
                    print(f"[scada] {addr} CRC OK | {cmd_name} (0x{cmd:02X}) | payload={text}", flush=True)
                    ack_body = json.dumps(
                        {"status": "ACK", "cmd": cmd_name, "bytes": len(payload)},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    conn.sendall(encode_frame(CMD_ACK, ack_body))
                    if args.once:
                        return 0
                    break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

进入最终交付篇：**[Step 5：5 模式 `edgellm_cli`、自动化压测、Modern CMake 与 STAR 简历模板 →](/edge-ai/project/step5-cli-bench-cmake-and-resume)**。

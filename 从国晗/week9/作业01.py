"""用支持工具调用的聊天模型调用本地 Python 计算器。运行 --help 查看配置。"""

import argparse
import json
import operator
import os
import sys
from decimal import Decimal, DecimalException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4.1-mini"
MAX_TOOL_ROUNDS = 4

OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "用两个数做加、减、乘、除。减法和除法按 left、right 的顺序计算。",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": list(OPERATIONS)},
                "left": {"type": "number", "description": "第一个数"},
                "right": {"type": "number", "description": "第二个数"},
            },
            "required": ["operation", "left", "right"],
            "additionalProperties": False,
        },
    },
}

SYSTEM_PROMPT = (
    "如果是算术题，先检查用户是否给出了两个操作数。"
    "把用户写出来的数字原样传给 calculate，0 也要原样传入。"
    "缺少操作数时只提问，不要猜数字。问候或知识解释直接回复。"
    "算术回答必须依据工具结果。工具报错时，解释错误。"
)


def calculate(arguments):
    """把模型给出的 JSON 参数转成 Decimal，再执行指定的四则运算。"""
    try:
        parameters = json.loads(arguments, parse_float=Decimal, parse_int=Decimal)
    except (ValueError, TypeError, DecimalException):
        return {"error": "计算参数必须是合法的 JSON。"}

    if not isinstance(parameters, dict) or parameters.keys() != {"operation", "left", "right"}:
        return {"error": "需要提供 operation、left 和 right。"}

    operation = parameters["operation"]
    left = parameters["left"]
    right = parameters["right"]
    if not isinstance(operation, str) or operation not in OPERATIONS:
        return {"error": "只支持加、减、乘、除。"}
    if not all(isinstance(number, Decimal) and number.is_finite() for number in (left, right)):
        return {"error": "left 和 right 必须是有限数字。"}
    if operation == "divide" and right == 0:
        return {"error": "除数不能为 0。"}

    try:
        result = OPERATIONS[operation](left, right)
    except DecimalException:
        return {"error": "数字超出了计算器的处理范围。"}
    # 用字符串返回结果，JSON 编码时可以保留 Decimal 的精度。
    return {"result": str(result)}


def request_model(base_url, api_key, model, messages):
    """提交聊天消息与工具定义，取出模型的下一条消息。"""
    payload = {
        "model": model,
        "messages": messages,
        "tools": [CALCULATOR_TOOL],
        "tool_choice": "auto",
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(request, timeout=60) as response:
            reply = json.load(response)["choices"][0]["message"]
    except HTTPError as error:
        raise RuntimeError(f"模型接口返回 HTTP {error.code}，请核对地址、模型名和访问权限。") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("无法连接模型接口，请核对地址和网络。") from error
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError("模型接口未返回有效的聊天消息。") from error

    if not isinstance(reply, dict):
        raise RuntimeError("模型接口未返回有效的聊天消息。")
    return reply


def ask_model(question, base_url, api_key, model):
    """接收模型的工具请求，执行后把结果连同调用 ID 发回模型。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for round_index in range(MAX_TOOL_ROUNDS + 1):
        reply = request_model(base_url, api_key, model, messages)
        tool_calls = reply.get("tool_calls")
        if not tool_calls:
            answer = reply.get("content")
            if isinstance(answer, str) and answer.strip():
                return answer
            raise RuntimeError("模型没有返回可显示的回答。")

        if round_index == MAX_TOOL_ROUNDS:
            raise RuntimeError("模型达到计算器调用轮次上限。")

        messages.append({"role": "assistant", "content": reply.get("content"), "tool_calls": tool_calls})
        for call in tool_calls:
            function = call["function"]
            tool_name = function["name"]
            arguments = function["arguments"]
            print(f"[模型] 调用 {tool_name}，参数 {arguments}")

            result = calculate(arguments) if tool_name == "calculate" else {"error": "未知工具。"}
            tool_output = json.dumps(result, ensure_ascii=False)
            print(f"[工具] 返回 {tool_output}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": tool_output})


def main():
    parser = argparse.ArgumentParser(
        description="让大模型按需调用 Python 四则运算工具。",
        epilog="可通过 OPENAI_BASE_URL、OPENAI_MODEL 和 OPENAI_API_KEY 配置兼容的模型接口。",
    )
    parser.add_argument("question", nargs="?", help="自然语言问题。省略时在终端输入。")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL), help="支持工具调用的模型名。")
    options = parser.parse_args()
    base_url = os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL).rstrip("/")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if base_url == OPENAI_BASE_URL and not api_key:
        parser.exit(2, "请设置 OPENAI_API_KEY，或通过 OPENAI_BASE_URL 指定其他兼容接口。\n")

    try:
        question = options.question if options.question is not None else input("请输入问题：")
    except (EOFError, KeyboardInterrupt):
        return 1
    if not question.strip():
        parser.exit(2, "请输入一个问题。\n")

    try:
        answer = ask_model(question, base_url, api_key, options.model)
    except RuntimeError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1

    print(f"[回答] {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

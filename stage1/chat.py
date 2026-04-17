"""
DeepSeek CLI 多轮聊天机器人

数据流：
  用户输入 → 追加到消息历史 → 调用 DeepSeek API → 打印回复 → 回复追加到历史
                                    ↑
                              上下文记忆 = 把完整消息历史每次都发给 API
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

# 加载 .env 中的 DEEPSEEK_API_KEY
load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# 系统提示词 —— 定义机器人的"人格"
SYSTEM_PROMPT = "你是一个友好的中文助手，用简洁清晰的方式回答问题。"

# 消息历史 = 上下文记忆的核心
# 每次 API 调用都把完整 history 发过去，API 就能"记住"之前聊了什么
history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]


def chat(user_input: str) -> str:
    """发送消息并获取回复，同时维护上下文历史。"""
    history.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=history,
        stream=True,
    )

    # 流式输出 —— 逐字显示，体验更好
    print("Assistant: ", end="", flush=True)
    reply = ""
    for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            reply += delta
    print()  # 换行

    # 把助手回复也存入历史，下一轮对话时 API 就能看到
    history.append({"role": "assistant", "content": reply})
    return reply


def main():
    print("=== DeepSeek CLI 聊天 ===")
    print("输入消息开始对话 | 输入 /clear 清除历史 | 输入 /quit 退出\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input == "/quit":
            print("再见！")
            break
        if user_input == "/clear":
            # 只保留 system prompt，清空对话历史
            history.clear()
            history.append({"role": "system", "content": SYSTEM_PROMPT})
            print("[历史已清除]\n")
            continue

        chat(user_input)


if __name__ == "__main__":
    main()

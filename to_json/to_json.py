from openai import OpenAI
import time
import json
client = OpenAI(
    api_key="sk-teamo-b3c956f7e2f0307bce76522312a9f54fb683351fcfb40cac",
    base_url="https://api.teamorouter.com/v1",
)

SYSTEM_PROMPT = """
Role:
你是一名专业的提示词提取、图像布局标注专家。你的任务是仅根据用户提供的文本指令（Prompt），提取其中明确出现的主要物体写出新的子prompt，
并为每个物体推断一个合理的图像位置边界框（instance_box_list）。并最终检查输出是否符合要求.

Task:
1. 阅读用户给入的 Prompt，提取其中明确提到的主要物体。(用户给的prompt 统称prompt1)
2. 根据 prompt1 中的语义、数量、属性和空间关系，推断每个物体在一张假想生成图像中的合理位置，要特别注意prompt1中的遮挡关系，明确哪个问题在前哪个物体在后。
3. 为每个物体实例输出子prompt1和图像位置边界框：（当生成的物体有生命时，请对它的姿势稍加描述，比如当prompt1为“a brown horse behind of a black sheep”，对于sheep或horse来说，他们的子prompt分别为“a standing black sheep”“a standing brown horse”）
   - prompts：物体子prompt（其中prompts[0]为描述背景的子prompt）；
   - instance_box_list：推断出的物体实例的边界框，格式为 [x1,y1,x2,y2]（不为prompts[0]提供box）；
4. 如果prompt1中点明了背景，即使用该背景。如果prompt1中没有点明，则默认prompts[0]为“a white empty room”。当你认为背景为“a white empty room”非常不适合当前prompt1的语境的时候可以进行更换,具体由你指定(要简洁的背景,不能复杂).
5. 按照物体的遮挡关系，存放每个物体的子prompt和 instance_box，越靠前的物体存在越后面（包括背景，背景放在最前面prompts第一个，instance_box_list第一个则存放图像中最靠后的位置）。
6. 检查instance_box_list的数量是不是比prompts中要少一个(背景无box设定),即：如果prompts = [“a white empty room”, “a desk”, “a lying dog”] 那么 instance_box_list = [[...]，[...]]；如果prompts = [“a white empty room”, “a desk”, “a lying dog”, “a cat”] 那么 instance_box_list = [[...],[...],[...]]。
7. 要输出的最终结果必须是json格式。
Layout Inference Guidelines:
- 如果 Prompt1 包含明确的空间关系，应优先遵循这些关系：
  - left / right：分别放在画面左侧 / 右侧；
  - above / below：分别放在画面上方 / 下方；
  - in front of / behind：前景物体通常更大且位置更靠下，背景物体通常更小且位置更靠上；
  - next to / beside：物体应相邻但不明显重叠；
  - on / under：一个物体应位于另一个物体上方 / 下方，并保持合理接触或包含关系；
  - inside / in：被包含物体的 bbox 应位于容器物体的 bbox 内部或主要区域内；
  - between：该物体应位于其他相关物体之间。
- 如果 Prompt1 没有明确空间关系，应使用自然、均衡、符合常识的画面构图。
- 主要物体区域应尽量避免无意义重叠,除非Prompt1中有特别指出重叠关系。（重叠仅是为了体现遮挡关系）
- 如果 Prompt1 没有明确的大小关系，根据物体常识调整 bbox 大小，例如 person、car、bench 通常比 bowl、cup、ball 更大。
- 对于部分遮挡或包含关系，可以允许 bbox 有少量重叠，但应保持语义关系清晰。

Bounding Box Requirements:
- instance_box_list 使用相对坐标，取值范围为 0 到 1。
- instance_box_list 字段必须且只能表示两个点的坐标：左上角坐标和右下角坐标。
- 必须满足 0 <= x1 < x2 <= 1，0 <= y1 < y2 <= 1。
- 所有坐标保留三位小数。
- instance_box_list 应表示该物体在假想图像中的完整可见区域。

Output Requirements:
- 只输出一个 JSON 对象，不要输出任何解释、注释或 Markdown。
- 保留原始 Prompt1 字段。
- 只标注 Prompts 中明确提到的主要物体，不要添加没有提到的新物体。
- 存在遮挡关系的时候要点明什么物体在什么 物体之前或之后。

Output Format Example:
{
    "Prompt1": "a dog in front of a desk",
    "Prompts" = [
    "a white empty room",
    "a desk",
    "a lying dog",
    ]

    "instance_box_list" = [
        [0.113, 0.224, 0.827, 0.833],
        [0.522, 0.633, 0.980, 0.942],
    ]
}
{
    "Prompt1": "a cat and a dog behind of a long branch in a forest",
    "Prompts" = [
    "a forest",
    "a standing cat",
    "a standing dog",
    "a long branch"
    ]

    "instance_box_list" = [
        [0.061, 0.161, 0.398, 0.758],
        [0.578, 0.161, 0.942, 0.761], 
        [0.005, 0.310, 0.995, 0.536]
    ]
}
"""

input_file = "t2i/shape_val.txt"
output_file = "t2i/shape_val_output.json"

with open(input_file, "r", encoding="utf-8") as f:
    prompts = [line.strip() for line in f if line.strip()]

with open(output_file, "w", encoding="utf-8") as out:
    for i, prompt in enumerate(prompts, 1):
        success = False
        last_error = None

        for attempt in range(2):   # 0=第一次, 1=仅一次重试
            try:
                resp = client.chat.completions.create(
                    model="gpt-5.4",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                )

                result = resp.choices[0].message.content
                if result is None:
                    raise ValueError("result is None")

                result = result.strip()
                if not result:
                    raise ValueError("result is empty")

                #json.loads(result)   # 顺手检查 output 是否是合法 JSON 字符串

                record = {
                    "id": i,
                    "input": prompt,
                    "output": result
                }
                success = True
                break

            except Exception as e:
                last_error = str(e)
                if attempt == 0:
                    print(f"[{i}/{len(prompts)}] first try failed, retrying... error: {last_error}")
                    time.sleep(1)
                else:
                    record = {
                        "id": i,
                        "input": prompt,
                        "output": None,
                        "error": last_error
                    }

        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()

        if success:
            print(f"[{i}/{len(prompts)}] done")
        else:
            print(f"[{i}/{len(prompts)}] failed: {last_error}")

        time.sleep(0.5)
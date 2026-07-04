import json

file_path = "t2i/shape_val_output.json"

bad_ids = []

with open(file_path, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue

        try:
            row = json.loads(line)          # 第一层：每行一个 JSON 对象
            output_obj = json.loads(row["output"])   # 第二层：output 是字符串形式的 JSON
        except Exception as e:
            print(f"第 {line_num} 行解析失败, id={row.get('id') if 'row' in locals() else None}, error={e}")
            continue

        item_id = row.get("id")
        prompts = output_obj.get("Prompts")
        instance_box_list = output_obj.get("instance_box_list")

        if not isinstance(prompts, list) or not isinstance(instance_box_list, list):
            print(f"id={item_id} 字段类型异常")
            bad_ids.append(item_id)
            continue

        if len(prompts) != len(instance_box_list) + 1:
            bad_ids.append(item_id)

print("未达标的 id：", bad_ids)
print("未达标总数：", len(bad_ids))
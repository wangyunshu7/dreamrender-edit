# ASCEND_RT_VISIBLE_DEVICES=5 python teaser/pool_ball/scripts.py  --use_sam_enhance
import math

import torch
is_npu = False
# try:
#     import torch_npu
#     from torch_npu.contrib import transfer_to_npu
#     is_npu = True
# except:
#     pass
# import sys
# sys.path.append('/workspace/DreamRenderer')
from pipeline import FluxPipeline
from PIL import Image
from process_new import FluxNewAttnProcessor
from utils import get_all_processor_keys
import argparse
import os
import yaml
from tqdm import tqdm
from utils import seed_everything,get_token_indices,DependencyParsing
import json
import random

parser = argparse.ArgumentParser(description='DreamRenderer Inference')


parser.add_argument('--res', type=int, default=1024)
parser.add_argument('--num_inference_steps', type=int, default=28)
parser.add_argument('--vital_blocks_list', default=[0, 1, 2, 3, 18, 38, 45, 48, 50, 53, 54], type=list)
#parser.add_argument('--vital_blocks_list', default=list(range(57)), type=list)
parser.add_argument('--num_instance_text_token', default=200, type=int)
parser.add_argument('--num_global_text_token', default=200, type=int)
parser.add_argument('--visualize_attn', default=False, type=bool)
parser.add_argument('--blend_ratio', default=0.2, type=float)
parser.add_argument('--hard_text_blocks_list', default=[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32], type=list)
args = parser.parse_args()



if __name__ == '__main__':

    if not os.path.exists("/sys/fs/cgroup/models/flux"):
        flux_path = "/root/autodl-tmp/models/flux"
    else:
        flux_path = "/root/autodl-tmp/models/flux"

    pipe = FluxPipeline.from_pretrained(flux_path, torch_dtype=torch.bfloat16).to("cuda")
    all_processor_keys_flux = get_all_processor_keys(pipe.transformer)
    # with open("all_processor_keys_flux.json", "w", encoding="utf-8") as f:
    #     json.dump(all_processor_keys_flux, f, ensure_ascii=False, indent=2)
    attn_processors = {}
    for key in all_processor_keys_flux:
        attn_processors[key] = FluxNewAttnProcessor()
    pipe.transformer.set_attn_processor(attn_processors)

    blend_step = math.ceil(args.num_inference_steps * args.blend_ratio)

    


    
    #seed = 267869123
    # prompt1 = 'sixteen balls.'
    # prompts = ['sixteen balls..', 'A shiny red pool ball resting on the table, prominently engraved with a bold white circle containing the number "1" clearly visible on its glossy surface..', "A shiny blue pool ball resting on the table, prominently engraved with a bold white circle containing the number '2' clearly visible on its glossy surface..", "A shiny yellow pool ball resting on the table, prominently engraved with a bold white circle containing the number '3' clearly visible on its glossy surface..", "A shiny green pool ball resting on the table, prominently engraved with a bold white circle containing the number '4' clearly visible on its glossy surface..", "A shiny purple pool ball resting on the table, prominently engraved with a bold white circle containing the number '5' clearly visible on its glossy surface..", "A shiny orange pool ball resting on the table, prominently engraved with a bold white circle containing the number '6' clearly visible on its glossy surface..", "A shiny magenta pool ball resting on the table, prominently engraved with a bold white circle containing the number '7' clearly visible on its glossy surface..", "A shiny black pool ball resting on the table, prominently engraved with a bold white circle containing the number '8' clearly visible on its glossy surface..", "A shiny pink pool ball resting on the table, prominently engraved with a bold white circle containing the number '9' clearly visible on its glossy surface..", "A shiny turquoise pool ball resting on the table, prominently engraved with a bold white circle containing the number '10' clearly visible on its glossy surface..", "A shiny gold pool ball resting on the table, prominently engraved with a bold white circle containing the number '11' clearly visible on its glossy surface..", "A shiny silver pool ball resting on the table, prominently engraved with a bold white circle containing the number '12' clearly visible on its glossy surface..", "A shiny maroon pool ball resting on the table, prominently engraved with a bold white circle containing the number '13' clearly visible on its glossy surface..", "A shiny teal pool ball resting on the table, prominently engraved with a bold white circle containing the number '14' clearly visible on its glossy surface..", "A shiny lavender pool ball resting on the table, prominently engraved with a bold white circle containing the number '15' clearly visible on its glossy surface..", 'A pure white pool ball..']
    # instance_box_list = [[0.046875, 0.046875, 0.265625, 0.28125], [0.265625, 0.046875, 0.484375, 0.28125], [0.484375, 0.046875, 0.7109375, 0.28125], [0.7109375, 0.046875, 0.9296875, 0.28125], [0.046875, 0.28125, 0.265625, 0.484375], [0.265625, 0.28125, 0.484375, 0.484375], [0.484375, 0.28125, 0.7109375, 0.484375], [0.7109375, 0.28125, 0.9375, 0.4921875], [0.046875, 0.484375, 0.265625, 0.7109375], [0.265625, 0.484375, 0.4921875, 0.7109375], [0.4921875, 0.484375, 0.71875, 0.7109375], [0.71875, 0.4921875, 0.9453125, 0.7109375], [0.046875, 0.7109375, 0.265625, 0.9296875], [0.265625, 0.7109375, 0.4921875, 0.9453125], [0.4921875, 0.7109375, 0.71875, 0.9453125], [0.71875, 0.7109375, 0.9453125, 0.9453125]]
    # control_image = Image.open('data/balls_depth.png').convert('RGB')

    # prompt1 = 'A bee in front of a mouse in grassland'
    # prompts = ["grassland","A small brown mouse with rounded ears","A glossy bee with detailed wings"]
    # instance_box_list = [
    # [0.102, 0.405, 0.684, 0.766],
    # [0.444, 0.580, 0.791, 0.899]
    # ]
    # prompt1 = 'a round bagel and a rectangular breakfast sandwich'
    # prompts = ["a white empty room","a round bagel","a rectangular breakfast sandwich"]
    # instance_box_list = [
    # [0.075, 0.596, 0.411, 0.963],
    # [0.492, 0.597, 0.963, 0.971],
    # ]
    # prompt1 = 'A man in a black jacket standing in a kitchen next to a gray dog'
    # prompts = ["a kitchen", "a standing man in a black jacket", "a standing gray dog"]
    # instance_box_list = [
    #     [0.180, 0.180, 0.560, 0.920],
    #     [0.580, 0.500, 0.840, 0.860],
    # ]
    # prompt1 = 'a round bagel and a rectangular breakfast sandwich'
    # prompts = ["a room","a round bagel","a rectangular breakfast sandwich"]
    # instance_box_list = [
    # [0.075, 0.596, 0.411, 0.963],
    # [0.492, 0.597, 0.963, 0.971]
    # ]
    # prompt1 = 'a plastic cutlery and a glass mirror'
    # prompts = ["a white empty room","a plastic cutlery","a glass mirror"]
    # instance_box_list = [
    # [0.120, 0.686, 0.466, 0.930],
    # [0.550, 0.339, 0.897, 0.931]
    # ]
    # prompt1 = 'a photo of a blue vase and a black banana'
    # prompts = ["a white empty room","a blue vase","a black banana"]
    # instance_box_list = [
    # [0.069, 0.267, 0.448, 0.803],
    # [0.473, 0.521, 0.966, 0.810]
    # ]
    # prompt1 = 'a photo of a yellow bicycle and a red motorcycle'
    # prompts = ["white empty room","a yellow bicycle","a red motorcycle"]
    # instance_box_list = [
    # [0.044, 0.031, 0.887, 0.436],
    # [0.052, 0.511, 0.928, 0.939]
    # ]
    # prompt1 = 'a cat and a dog in front of a sofa in a room'
    # prompts = ["a room","a sofa","a cat","a dog"]
    # instance_box_list = [
    # [0.031, 0.263, 0.988, 0.800],
    # [0.094, 0.438, 0.467, 0.802],
    # [0.512, 0.314, 0.961, 0.802]
    # ]
    # prompt1 = 'five cats and four clocks and two paints in a white empty studio background'
    # prompts = ["a white empty studio background","a round wooden wall clock","a vintage brass clock","a vintage brass clock","a black clock","a landscape painting with mountains","a abstract colorful painting","a orange tabby cat","a gray British Shorthair cat","a siamese cat","a calico cat","a maine Coon cat"]
    # instance_box_list = [
    # [0.03, 0.02, 0.19, 0.23],  # Round wooden wall clock
    # [0.23, 0.02, 0.39, 0.23],  # Black modern wall clock
    # [0.43, 0.02, 0.59, 0.23],  # Vintage brass clock
    # [0.63, 0.02, 0.79, 0.23],  # White clock

    # [0.225, 0.297, 0.448, 0.552],  # Landscape painting with mountains
    # [0.486, 0.297, 0.719, 0.552],   # Abstract colorful painting

    # [0.16, 0.58, 0.25, 0.82],  # Orange tabby cat
    # [0.29, 0.50, 0.38, 0.82],  # Gray British Shorthair
    # [0.42, 0.57, 0.51, 0.82],  # Siamese cat
    # [0.55, 0.58, 0.64, 0.82],  # Calico cat
    # [0.68, 0.55, 0.80, 0.83],  # Maine Coon cat
    # ]
    prompt1 = 'four phones, a butterfly, and a bottle on a coffee table'
    prompts = [
        "a white empty room background",
        "a wooden coffee table",
        "a sleek black smartphone",
        "a slim silver smartphone",
        "a dark blue smartphone lying flat on the ground",
        "a white smartphone lying flat on the ground",
        "a delicate butterfly with soft colorful wings",
        "a clear glass bottle",
    ]
    instance_box_list = [
        [0.16, 0.42, 0.84, 0.88],  # coffee table
        [0.414, 0.261, 0.600, 0.549],  # phone 1
        [0.620, 0.264, 0.820, 0.550],  # phone 2
        [0.050, 0.766, 0.409, 0.944],  # phone 3
        [0.453, 0.794, 0.766, 0.952],  # phone 4
        [0.030, 0.039, 0.231, 0.192],  # butterfly
        [0.153, 0.211, 0.384, 0.614],  # bottle
    ]
    # prompt1 = 'five dogs and four lights and two paints in a white empty studio background'
    # prompts = ["a white empty studio background","a wall lamp","a wall lamp","a wall lamp","a wall lamp","a landscape painting with mountains","a abstract colorful painting","a brown dog","a black dog","a white dog","a gray dog","a spotted dog"]
    # instance_box_list = [
    # [0.03, 0.02, 0.19, 0.23],  # Round wooden wall clock
    # [0.23, 0.02, 0.39, 0.23],  # Black modern wall clock
    # [0.43, 0.02, 0.59, 0.23],  # Vintage brass clock
    # [0.63, 0.02, 0.79, 0.23],  # White clock

    # [0.225, 0.297, 0.448, 0.552],  # Landscape painting with mountains
    # [0.486, 0.297, 0.719, 0.552],   # Abstract colorful painting

    # [0.16, 0.58, 0.25, 0.82],  # Orange tabby cat
    # [0.29, 0.50, 0.38, 0.82],  # Gray British Shorthair
    # [0.42, 0.57, 0.51, 0.82],  # Siamese cat
    # [0.55, 0.58, 0.64, 0.82],  # Calico cat
    # [0.68, 0.55, 0.80, 0.83],  # Maine Coon cat
    # ]
    # prompt1 = "two cakes, three horses and one lemon"

    # prompts = [
    #     "a white empty studio background",
    #     "a white cake",
    #     "a pink cake",
    #     "a standing horse",
    #     "a standing horse",
    #     "a standing horse",
    #     "a fresh yellow lemon",
    # ]

    # instance_box_list = [
    #     [0.041, 0.736, 0.348, 0.913],  # cake 1
    #     [0.391, 0.644, 0.734, 0.817],  # cake 2

    #     [0.014, 0.041, 0.289, 0.513],  # horse 1
    #     [0.319, 0.030, 0.609, 0.506],  # horse 2
    #     [0.652, 0.039, 0.964, 0.567],  # horse 3

    #     [0.772, 0.778, 0.994, 0.978],  # lemon
    # ]
    data_name = 'test_val'
    ignore_dp_failure = True
    
    DP = DependencyParsing()
    indices, subjects = zip(
        *[DP.parse(prompt, ignore_dp_failure) for prompt in prompts])
    assert all(len(ind) > 0 for ind in indices), \
        f"Dependency Parsing error: subject indices contain empty cases, please rephrase your prompts or set ignore_dp_failure=True, indices: {indices}"
    subjects = ['+'.join(sub) for sub in subjects]

    subjects = subjects[1:]
    print(subjects)
    indices_list = []
    for i,subject in enumerate(subjects):
        t5_token_indice, _ = get_token_indices(prompts[i+1], subject, pipe.tokenizer_2)
        indices_list.append(t5_token_indice)
    print(indices_list)

    for i in range(5):
        seed = random.randint(0, 10000000000)
        #seed = 9965645637
        images = pipe(
            prompt=prompt1,
            prompt_2='$BREAKFLAG$'.join(prompts),
            height=args.res,
            width=args.res,
            num_inference_steps=args.num_inference_steps,
            guidance_scale= 3.5,
            generator=torch.Generator().manual_seed(seed),
            instance_box_list = instance_box_list,
            vital_blocks_list = args.vital_blocks_list,
            num_instance_text_token = args.num_instance_text_token,
            num_global_text_token = args.num_global_text_token,
            visualize_attn = args.visualize_attn,
            blend_step = blend_step,
            hard_text_blocks_list = args.hard_text_blocks_list,
            indices_list = indices_list
        ).images
        prompt_dir = os.path.join('turn1', data_name, prompt1)
        if not os.path.exists(prompt_dir):
            os.makedirs(prompt_dir)
        path = os.path.join(prompt_dir, f'{seed}.png')
        images[0][0].save(path)
    

# else:
# print('Length of four data lists are not the same')
# exit()

import os
import random

import torch
from diffusers import FluxPipeline

if not os.path.exists("/sys/fs/cgroup/models/flux"):
    flux_path = "/root/autodl-tmp/models/flux"
else:
    flux_path = "/root/autodl-tmp/models/flux"

pipe = FluxPipeline.from_pretrained(flux_path, torch_dtype=torch.bfloat16).to("cuda")
for i in range(1):
    seed = random.randint(0, 10000000000)
    seed = 3265006683
    prompt = "a rectangular breakfast sandwich"
    image = pipe(
        prompt,
        height=784,
        width=526,
        guidance_scale= 3.5,
        num_inference_steps=28,
        max_sequence_length=512,
        generator=torch.Generator("cpu").manual_seed(seed)
    ).images[0]
    image.save("flux-dev-{}.png".format(seed))

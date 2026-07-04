# Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import matplotlib.pyplot as plt
import inspect
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor,CLIPTextModel,CLIPTokenizer,CLIPVisionModelWithProjection,T5EncoderModel,T5TokenizerFast


from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.loaders import FluxIPAdapterMixin, FluxLoraLoaderMixin, FromSingleFileMixin, TextualInversionLoaderMixin
from diffusers.models import AutoencoderKL, FluxTransformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import (
    USE_PEFT_BACKEND,
    deprecate,
    is_torch_xla_available,
    logging,
    replace_example_docstring,
    scale_lora_layers,
    unscale_lora_layers,
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
from  PIL import Image, ImageDraw, ImageFont
import os
from process_new import FluxNewAttnProcessor
from utils import fn_get_otsu_mask
if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import FluxPipeline

        >>> pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
        >>> pipe.to("cuda")
        >>> prompt = "A cat holding a sign that says hello world"
        >>> # Depending on the variant being used, the pipeline call will slightly vary.
        >>> # Refer to the pipeline documentation for more details.
        >>> image = pipe(prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
        >>> image.save("flux.png")
        ```
"""


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: int | None = None,
    device: str | torch.device | None = None,
    timesteps: list[int] | None = None,
    sigmas: list[float] | None = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`list[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`list[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


class FluxPipeline(
    DiffusionPipeline,
    FluxLoraLoaderMixin,
    FromSingleFileMixin,
    TextualInversionLoaderMixin,
    FluxIPAdapterMixin,
):
    r"""
    The Flux pipeline for text-to-image generation.

    Reference: https://blackforestlabs.ai/announcing-black-forest-labs/

    Args:
        transformer ([`FluxTransformer2DModel`]):
            Conditional Transformer (MMDiT) architecture to denoise the encoded image latents.
        scheduler ([`FlowMatchEulerDiscreteScheduler`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded image latents.
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode images to and from latent representations.
        text_encoder ([`CLIPTextModel`]):
            [CLIP](https://huggingface.co/docs/transformers/model_doc/clip#transformers.CLIPTextModel), specifically
            the [clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) variant.
        text_encoder_2 ([`T5EncoderModel`]):
            [T5](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5EncoderModel), specifically
            the [google/t5-v1_1-xxl](https://huggingface.co/google/t5-v1_1-xxl) variant.
        tokenizer (`CLIPTokenizer`):
            Tokenizer of class
            [CLIPTokenizer](https://huggingface.co/docs/transformers/en/model_doc/clip#transformers.CLIPTokenizer).
        tokenizer_2 (`T5TokenizerFast`):
            Second Tokenizer of class
            [T5TokenizerFast](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5TokenizerFast).
    """

    model_cpu_offload_seq = "text_encoder->text_encoder_2->image_encoder->transformer->vae"
    _optional_components = ["image_encoder", "feature_extractor"]
    _callback_tensor_inputs = ["latents", "prompt_embeds"]

    def __init__(
        self,
        scheduler: FlowMatchEulerDiscreteScheduler,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        text_encoder_2: T5EncoderModel,
        tokenizer_2: T5TokenizerFast,
        transformer: FluxTransformer2DModel,
        image_encoder: CLIPVisionModelWithProjection = None,
        feature_extractor: CLIPImageProcessor = None,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
            scheduler=scheduler,
            image_encoder=image_encoder,
            feature_extractor=feature_extractor,
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1) if getattr(self, "vae", None) else 8
        # Flux latents are turned into 2x2 patches and packed. This means the latent width and height has to be divisible
        # by the patch size. So the vae scale factor is multiplied by the patch size to account for this
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        self.tokenizer_max_length = (
            self.tokenizer.model_max_length if hasattr(self, "tokenizer") and self.tokenizer is not None else 77
        )
        self.default_sample_size = 128

    def _get_t5_prompt_embeds(
        self,
        prompt: str | list[str] = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        num_instance_text_token = 200,
        num_global_text_token = 200,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt  # ['Two birds. a bird is robot; a bird is Flamebird;']
        batch_size = len(prompt)
        instance_text_index_lst = []
        assert len(prompt) == 1
        prompts = prompt[0].split('$BREAKFLAG$')
        prompt_embeds_list = []
        attention_masks_dict = {}  # 保存每个分支的 attention mask
        text_input_ids_dict = {}  # 保存每个分支的 input_ids
        begin_idx = 0
        for i, prompt in enumerate(prompts):
            text_inputs = self.tokenizer_2(
                [prompt],
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                return_length=False,
                return_overflowing_tokens=False,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids
            attn_mask = text_inputs.attention_mask  # 获取 attention mask
            prompt_embeds = self.text_encoder_2(text_input_ids.to(device), output_hidden_states=False)[0]
            dtype = self.text_encoder_2.dtype
            prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
            if i == 0:
                    _instance_token_num = num_global_text_token
                    prompt_embeds_list.append(prompt_embeds[[0], :_instance_token_num, :].contiguous() )
                    instance_text_index = torch.arange(begin_idx, begin_idx+_instance_token_num).int()
                    instance_text_index_lst.append(instance_text_index)
                    # 保存全局分支的 attention mask (截取到有效长度)
                    attention_masks_dict[f"branch_0"] = attn_mask[0, :_instance_token_num].to(device)
                    # 保存全局分支的 input_ids (用于解码真实文本)
                    text_input_ids_dict[f"branch_0"] = text_input_ids[0, :_instance_token_num].cpu()
                    begin_idx += _instance_token_num
            else:
                prompt_embeds_list.append( prompt_embeds[[0], :num_instance_text_token, :].contiguous() )
                instance_text_index = torch.arange(begin_idx, begin_idx+num_instance_text_token).int()
                instance_text_index_lst.append(instance_text_index)
                # 保存实例分支的 attention mask
                attention_masks_dict[f"branch_{i}"] = attn_mask[0, :num_instance_text_token].to(device)
                # 保存实例分支的 input_ids (用于解码真实文本)
                text_input_ids_dict[f"branch_{i}"] = text_input_ids[0, :num_instance_text_token].cpu()
                begin_idx += num_instance_text_token
        # 保存到实例属性供可视化使用
        self._last_text_input_ids = text_input_ids_dict
        prompt_embeds = torch.cat(prompt_embeds_list, dim=1)

        _, seq_len, _ = prompt_embeds.shape

        # duplicate text embeddings and attention mask for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        return prompt_embeds, instance_text_index_lst, seq_len, attention_masks_dict

    def _get_clip_prompt_embeds(
        self,
        prompt: str | list[str],
        num_images_per_prompt: int = 1,
        device: torch.device | None = None,
    ):
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        if isinstance(self, TextualInversionLoaderMixin):
            prompt = self.maybe_convert_prompt(prompt, self.tokenizer)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer_max_length,
            truncation=True,
            return_overflowing_tokens=False,
            return_length=False,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer.batch_decode(untruncated_ids[:, self.tokenizer_max_length - 1 : -1])
            logger.warning(
                "The following part of your input was truncated because CLIP can only handle sequences up to"
                f" {self.tokenizer_max_length} tokens: {removed_text}"
            )
        prompt_embeds = self.text_encoder(text_input_ids.to(device), output_hidden_states=False)

        # Use pooled output of CLIPTextModel
        prompt_embeds = prompt_embeds.pooler_output
        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder.dtype, device=device)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, -1)

        return prompt_embeds

    def encode_prompt(
        self,
        prompt: str | list[str],
        prompt_2: str | list[str] | None = None,
        device: torch.device | None = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: torch.FloatTensor | None = None,
        pooled_prompt_embeds: torch.FloatTensor | None = None,
        max_sequence_length: int = 512,
        lora_scale: float | None = None,
        num_instance_text_token = 200,
        num_global_text_token = 200,
    ):
        r"""

        Args:
            prompt (`str` or `list[str]`, *optional*):
                prompt to be encoded
            prompt_2 (`str` or `list[str]`, *optional*):
                The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                used in all text-encoders
            device: (`torch.device`):
                torch device
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
                If not provided, pooled text embeddings will be generated from `prompt` input argument.
            lora_scale (`float`, *optional*):
                A lora scale that will be applied to all LoRA layers of the text encoder if LoRA layers are loaded.
        """
        device = device or self._execution_device

        # set lora scale so that monkey patched LoRA
        # function of text encoder can correctly access it
        if lora_scale is not None and isinstance(self, FluxLoraLoaderMixin):
            self._lora_scale = lora_scale

            # dynamically adjust the LoRA scale
            if self.text_encoder is not None and USE_PEFT_BACKEND:
                scale_lora_layers(self.text_encoder, lora_scale)
            if self.text_encoder_2 is not None and USE_PEFT_BACKEND:
                scale_lora_layers(self.text_encoder_2, lora_scale)

        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

            # We only use the pooled prompt output from the CLIPTextModel
            pooled_prompt_embeds = self._get_clip_prompt_embeds(
                prompt=prompt,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
            )
            prompt_embeds, instance_text_index_lst, seq_len, attention_masks_dict = self._get_t5_prompt_embeds(
                prompt=prompt_2,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                num_instance_text_token=num_instance_text_token,
                num_global_text_token=num_global_text_token,
            )

        if self.text_encoder is not None:
            if isinstance(self, FluxLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder, lora_scale)

        if self.text_encoder_2 is not None:
            if isinstance(self, FluxLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder_2, lora_scale)

        dtype = self.text_encoder.dtype if self.text_encoder is not None else self.transformer.dtype
        text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=dtype)

        return prompt_embeds, pooled_prompt_embeds, text_ids, instance_text_index_lst, seq_len, attention_masks_dict

    def encode_image(self, image, device, num_images_per_prompt):
        dtype = next(self.image_encoder.parameters()).dtype

        if not isinstance(image, torch.Tensor):
            image = self.feature_extractor(image, return_tensors="pt").pixel_values

        image = image.to(device=device, dtype=dtype)
        image_embeds = self.image_encoder(image).image_embeds
        image_embeds = image_embeds.repeat_interleave(num_images_per_prompt, dim=0)
        return image_embeds

    def prepare_ip_adapter_image_embeds(
        self, ip_adapter_image, ip_adapter_image_embeds, device, num_images_per_prompt
    ):
        image_embeds = []
        if ip_adapter_image_embeds is None:
            if not isinstance(ip_adapter_image, list):
                ip_adapter_image = [ip_adapter_image]

            if len(ip_adapter_image) != self.transformer.encoder_hid_proj.num_ip_adapters:
                raise ValueError(
                    f"`ip_adapter_image` must have same length as the number of IP Adapters. Got {len(ip_adapter_image)} images and {self.transformer.encoder_hid_proj.num_ip_adapters} IP Adapters."
                )

            for single_ip_adapter_image in ip_adapter_image:
                single_image_embeds = self.encode_image(single_ip_adapter_image, device, 1)
                image_embeds.append(single_image_embeds[None, :])
        else:
            if not isinstance(ip_adapter_image_embeds, list):
                ip_adapter_image_embeds = [ip_adapter_image_embeds]

            if len(ip_adapter_image_embeds) != self.transformer.encoder_hid_proj.num_ip_adapters:
                raise ValueError(
                    f"`ip_adapter_image_embeds` must have same length as the number of IP Adapters. Got {len(ip_adapter_image_embeds)} image embeds and {self.transformer.encoder_hid_proj.num_ip_adapters} IP Adapters."
                )

            for single_image_embeds in ip_adapter_image_embeds:
                image_embeds.append(single_image_embeds)

        ip_adapter_image_embeds = []
        for single_image_embeds in image_embeds:
            single_image_embeds = torch.cat([single_image_embeds] * num_images_per_prompt, dim=0)
            single_image_embeds = single_image_embeds.to(device=device)
            ip_adapter_image_embeds.append(single_image_embeds)

        return ip_adapter_image_embeds

    def check_inputs(
        self,
        prompt,
        prompt_2,
        height,
        width,
        negative_prompt=None,
        negative_prompt_2=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        pooled_prompt_embeds=None,
        negative_pooled_prompt_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=None,
    ):
        if height % (self.vae_scale_factor * 2) != 0 or width % (self.vae_scale_factor * 2) != 0:
            logger.warning(
                f"`height` and `width` have to be divisible by {self.vae_scale_factor * 2} but are {height} and {width}. Dimensions will be resized accordingly"
            )

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt_2 is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt_2`: {prompt_2} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        elif prompt_2 is not None and (not isinstance(prompt_2, str) and not isinstance(prompt_2, list)):
            raise ValueError(f"`prompt_2` has to be of type `str` or `list` but is {type(prompt_2)}")

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )
        elif negative_prompt_2 is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt_2`: {negative_prompt_2} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and pooled_prompt_embeds is None:
            raise ValueError(
                "If `prompt_embeds` are provided, `pooled_prompt_embeds` also have to be passed. Make sure to generate `pooled_prompt_embeds` from the same text encoder that was used to generate `prompt_embeds`."
            )
        if negative_prompt_embeds is not None and negative_pooled_prompt_embeds is None:
            raise ValueError(
                "If `negative_prompt_embeds` are provided, `negative_pooled_prompt_embeds` also have to be passed. Make sure to generate `negative_pooled_prompt_embeds` from the same text encoder that was used to generate `negative_prompt_embeds`."
            )

        if max_sequence_length is not None and max_sequence_length > 512:
            raise ValueError(f"`max_sequence_length` cannot be greater than 512 but is {max_sequence_length}")

    @staticmethod
    def _prepare_latent_image_ids(batch_size, height, width, device, dtype):
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
        latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]

        latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

        latent_image_ids = latent_image_ids.reshape(
            latent_image_id_height * latent_image_id_width, latent_image_id_channels
        )

        return latent_image_ids.to(device=device, dtype=dtype)

    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

        return latents

    @staticmethod
    def _unpack_latents(latents, height, width, vae_scale_factor):
        batch_size, num_patches, channels = latents.shape

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))

        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)

        latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

        return latents

    @staticmethod
    def _estimate_Z(B, I, h, w, gamma=0.9, eps=1e-6):
        # Simplified foreground-aware alpha mask (guidance.md). Estimate a saliency
        # map from the branch/global difference normalized by a robust background
        # scale (MAD), smooth it spatially, then soft-threshold to [0, 1].
        # B, I: [batch, h*w, C] packed latent tokens. Returns [batch, h*w, 1].
        batch, _, C = B.shape
        diff = (B - I).float()                                   # [batch, h*w, C]
        med = diff.median(dim=1, keepdim=True).values            # per-channel median
        mad = (diff - med).abs().median(dim=1, keepdim=True).values
        sigma_bg = mad * 1.4826 + eps                            # robust scale
        z = (diff / sigma_bg).pow(2).sum(dim=-1).sqrt()          # channel L2 -> [batch, h*w]
        z = z.pow(gamma)
        # spatial smoothing on the h x w grid (3x3 average pooling)
        z_grid = z.view(batch, 1, h, w)
        z_grid = F.avg_pool2d(z_grid, kernel_size=3, stride=1, padding=1)
        z = z_grid.view(batch, h * w)
        
        # soft threshold via 10th/90th percentiles
        lo = torch.quantile(z, 0.1, dim=1, keepdim=True)
        hi = torch.quantile(z, 0.9, dim=1, keepdim=True)
        alpha = ((z - lo) / (hi - lo + eps)).clamp(0.0, 1.0)
        return alpha.unsqueeze(-1).to(B.dtype)                   # [batch, h*w, 1]

    def _debug_decode_save(self, latents_region, H, W, path):
        # DEBUG: decode a (possibly partially-denoised) latent region to a PNG.
        # latents_region: [batch, H//16 * W//16, C]; H, W in pixels.
        lat = self._unpack_latents(latents_region, H, W, self.vae_scale_factor)
        lat = (lat / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        img = self.vae.decode(lat, return_dict=False)[0]
        img = self.image_processor.postprocess(img, output_type="pil")
        root_path = 'debug'
        if not os.path.exists(root_path):
            os.makedirs(root_path)
        path = os.path.join(root_path, path)
        img[0].save(path)
        print(f'[debug] saved {path}')


    def enable_vae_slicing(self):
        r"""
        Enable sliced VAE decoding. When this option is enabled, the VAE will split the input tensor in slices to
        compute decoding in several steps. This is useful to save some memory and allow larger batch sizes.
        """
        depr_message = f"Calling `enable_vae_slicing()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.enable_slicing()`."
        deprecate(
            "enable_vae_slicing",
            "0.40.0",
            depr_message,
        )
        self.vae.enable_slicing()

    def disable_vae_slicing(self):
        r"""
        Disable sliced VAE decoding. If `enable_vae_slicing` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        depr_message = f"Calling `disable_vae_slicing()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.disable_slicing()`."
        deprecate(
            "disable_vae_slicing",
            "0.40.0",
            depr_message,
        )
        self.vae.disable_slicing()

    def enable_vae_tiling(self):
        r"""
        Enable tiled VAE decoding. When this option is enabled, the VAE will split the input tensor into tiles to
        compute decoding and encoding in several steps. This is useful for saving a large amount of memory and to allow
        processing larger images.
        """
        depr_message = f"Calling `enable_vae_tiling()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.enable_tiling()`."
        deprecate(
            "enable_vae_tiling",
            "0.40.0",
            depr_message,
        )
        self.vae.enable_tiling()

    def disable_vae_tiling(self):
        r"""
        Disable tiled VAE decoding. If `enable_vae_tiling` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        depr_message = f"Calling `disable_vae_tiling()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.disable_tiling()`."
        deprecate(
            "disable_vae_tiling",
            "0.40.0",
            depr_message,
        )
        self.vae.disable_tiling()

    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))

        shape = (batch_size, num_channels_latents, height, width)

        if latents is not None:
            latent_image_ids = self._prepare_latent_image_ids(batch_size, height // 2, width // 2, device, dtype)
            return latents.to(device=device, dtype=dtype), latent_image_ids

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)

        latent_image_ids = self._prepare_latent_image_ids(batch_size, height // 2, width // 2, device, dtype)

        return latents, latent_image_ids

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def joint_attention_kwargs(self):
        return self._joint_attention_kwargs

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: str | list[str] = None,
        prompt_2: str | list[str] | None = None,
        negative_prompt: str | list[str] = None,
        negative_prompt_2: str | list[str] | None = None,
        true_cfg_scale: float = 1.0,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 28,
        sigmas: list[float] | None = None,
        guidance_scale: float = 3.5,
        num_images_per_prompt: int | None = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.FloatTensor | None = None,
        prompt_embeds: torch.FloatTensor | None = None,
        pooled_prompt_embeds: torch.FloatTensor | None = None,
        ip_adapter_image: PipelineImageInput | None = None,
        ip_adapter_image_embeds: list[torch.Tensor] | None = None,
        negative_ip_adapter_image: PipelineImageInput | None = None,
        negative_ip_adapter_image_embeds: list[torch.Tensor] | None = None,
        negative_prompt_embeds: torch.FloatTensor | None = None,
        negative_pooled_prompt_embeds: torch.FloatTensor | None = None,
        output_type: str | None = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: dict[str, Any] | None = None,
        callback_on_step_end: Callable[[int, int], None] | None = None,
        callback_on_step_end_tensor_inputs: list[str] = ["latents"],
        max_sequence_length: int = 512,
        instance_box_list = None,
        vital_blocks_list = [],
        num_instance_text_token = 200,
        num_global_text_token = 200,
        visualize_attn = False,
        blend_step = 10,
        hard_text_blocks_list = [],
        indices_list = []
    ):
        r"""
        Function invoked when calling the pipeline for generation.

        Args:
            prompt (`str` or `list[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
            prompt_2 (`str` or `list[str]`, *optional*):
                The prompt or prompts to be sent to `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                will be used instead.
            negative_prompt (`str` or `list[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `true_cfg_scale` is
                not greater than `1`).
            negative_prompt_2 (`str` or `list[str]`, *optional*):
                The prompt or prompts not to guide the image generation to be sent to `tokenizer_2` and
                `text_encoder_2`. If not defined, `negative_prompt` is used in all the text-encoders.
            true_cfg_scale (`float`, *optional*, defaults to 1.0):
                True classifier-free guidance (guidance scale) is enabled when `true_cfg_scale` > 1 and
                `negative_prompt` is provided.
            height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The height in pixels of the generated image. This is set to 1024 by default for the best results.
            width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The width in pixels of the generated image. This is set to 1024 by default for the best results.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            sigmas (`list[float]`, *optional*):
                Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
                their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
                will be used.
            guidance_scale (`float`, *optional*, defaults to 3.5):
                Embedded guiddance scale is enabled by setting `guidance_scale` > 1. Higher `guidance_scale` encourages
                a model to generate images more aligned with `prompt` at the expense of lower image quality.

                Guidance-distilled models approximates true classifer-free guidance for `guidance_scale` > 1. Refer to
                the [paper](https://huggingface.co/papers/2210.03142) to learn more.
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                One or a list of [torch generator(s)](https://pytorch.org/docs/stable/generated/torch.Generator.html)
                to make generation deterministic.
            latents (`torch.FloatTensor`, *optional*):
                Pre-generated noisy latents, sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor will be generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
                If not provided, pooled text embeddings will be generated from `prompt` input argument.
            ip_adapter_image: (`PipelineImageInput`, *optional*): Optional image input to work with IP Adapters.
            ip_adapter_image_embeds (`list[torch.Tensor]`, *optional*):
                Pre-generated image embeddings for IP-Adapter. It should be a list of length same as number of
                IP-adapters. Each element should be a tensor of shape `(batch_size, num_images, emb_dim)`. If not
                provided, embeddings are computed from the `ip_adapter_image` input argument.
            negative_ip_adapter_image:
                (`PipelineImageInput`, *optional*): Optional image input to work with IP Adapters.
            negative_ip_adapter_image_embeds (`list[torch.Tensor]`, *optional*):
                Pre-generated image embeddings for IP-Adapter. It should be a list of length same as number of
                IP-adapters. Each element should be a tensor of shape `(batch_size, num_images, emb_dim)`. If not
                provided, embeddings are computed from the `ip_adapter_image` input argument.
            negative_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            negative_pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated negative pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, pooled negative_prompt_embeds will be generated from `negative_prompt`
                input argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generate image. Choose between
                [PIL](https://pillow.readthedocs.io/en/stable/): `PIL.Image.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.flux.FluxPipelineOutput`] instead of a plain tuple.
            joint_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            callback_on_step_end (`Callable`, *optional*):
                A function that calls at the end of each denoising steps during the inference. The function is called
                with the following arguments: `callback_on_step_end(self: DiffusionPipeline, step: int, timestep: int,
                callback_kwargs: Dict)`. `callback_kwargs` will include a list of all tensors as specified by
                `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`list`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
            max_sequence_length (`int` defaults to 512): Maximum sequence length to use with the `prompt`.

        Examples:

        Returns:
            [`~pipelines.flux.FluxPipelineOutput`] or `tuple`: [`~pipelines.flux.FluxPipelineOutput`] if `return_dict`
            is True, otherwise a `tuple`. When returning a tuple, the first element is a list with the generated
            images.
        """

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            prompt_2,
            height,
            width,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt_2,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        lora_scale = (
            self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
        )
        has_neg_prompt = negative_prompt is not None or (
            negative_prompt_embeds is not None and negative_pooled_prompt_embeds is not None
        )
        do_true_cfg = true_cfg_scale > 1 and has_neg_prompt
        (
            prompt_embeds,
            pooled_prompt_embeds,
            text_ids,
            instance_text_index_lst,
            seq_len,
            _attention_masks_dict
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            lora_scale=lora_scale,
            num_instance_text_token=num_instance_text_token,
            num_global_text_token=num_global_text_token,
        )
        if do_true_cfg:
            (
                negative_prompt_embeds,
                negative_pooled_prompt_embeds,
                negative_text_ids,
            ) = self.encode_prompt(
                prompt=negative_prompt,
                prompt_2=negative_prompt_2,
                prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=negative_pooled_prompt_embeds,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                lora_scale=lora_scale,
                num_instance_text_token=num_instance_text_token,
                num_global_text_token=num_global_text_token,
            )

        # 4. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, latent_image_ids = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )
        ori_latents = latents
        # 5. Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        if hasattr(self.scheduler.config, "use_flow_sigmas") and self.scheduler.config.use_flow_sigmas:
            sigmas = None
        image_seq_len = latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )

        timestep_device = device
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            timestep_device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # handle guidance
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None

        if (ip_adapter_image is not None or ip_adapter_image_embeds is not None) and (
            negative_ip_adapter_image is None and negative_ip_adapter_image_embeds is None
        ):
            negative_ip_adapter_image = np.zeros((width, height, 3), dtype=np.uint8)
            negative_ip_adapter_image = [negative_ip_adapter_image] * self.transformer.encoder_hid_proj.num_ip_adapters

        elif (ip_adapter_image is None and ip_adapter_image_embeds is None) and (
            negative_ip_adapter_image is not None or negative_ip_adapter_image_embeds is not None
        ):
            ip_adapter_image = np.zeros((width, height, 3), dtype=np.uint8)
            ip_adapter_image = [ip_adapter_image] * self.transformer.encoder_hid_proj.num_ip_adapters

        if self.joint_attention_kwargs is None:
            self._joint_attention_kwargs = {}

        image_embeds = None
        negative_image_embeds = None
        if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
            image_embeds = self.prepare_ip_adapter_image_embeds(
                ip_adapter_image,
                ip_adapter_image_embeds,
                device,
                batch_size * num_images_per_prompt,
            )
        if negative_ip_adapter_image is not None or negative_ip_adapter_image_embeds is not None:
            negative_image_embeds = self.prepare_ip_adapter_image_embeds(
                negative_ip_adapter_image,
                negative_ip_adapter_image_embeds,
                device,
                batch_size * num_images_per_prompt,
            )
        position_mask_list = []
        for i in range(len(instance_box_list)):
            def change_box_to_mask(box, H, W): #H,W=64,64
                import math
                c1, r1, c2, r2 = box
                c1 = int(math.floor((W * c1)))
                c2 = int(math.ceil((W * c2)))
                r1 = int(math.floor((H * r1)))
                r2 = int(math.ceil((H * r2)))
                position_mask = torch.zeros(H, W)
                position_mask[r1: r2, c1: c2] = 1
                return position_mask
            instance_box_i = instance_box_list[i]
            position_mask_list.append(change_box_to_mask(instance_box_i, height // 16, width // 16))
        position_mask_list = [mask.bool() for mask in position_mask_list]
        # 6. Denoising loop
        # We set the index here to remove DtoH sync, helpful especially during compilation.
        # Check out more details here: https://github.com/huggingface/diffusers/pull/11696
        self.scheduler.set_begin_index(0)
        # reset cached attention masks/counter so a fresh run does not reuse stale state
        FluxNewAttnProcessor.soft_mask = None
        FluxNewAttnProcessor.hard_mask = None
        FluxNewAttnProcessor.guidance_mask = None
        FluxNewAttnProcessor.counter = 0
        
        # 设置注意力捕获参数
        if visualize_attn:
            FluxNewAttnProcessor.capture_attention = True
            FluxNewAttnProcessor.reset_attention_storage()
            # 从 encode_prompt 获取 attention_masks_dict (需要再次调用以获取)
            _, _, _, _, _, attn_masks = self.encode_prompt(
                prompt=prompt, prompt_2=prompt_2, device=device,
                num_images_per_prompt=1, max_sequence_length=max_sequence_length,
                num_instance_text_token=num_instance_text_token,
                num_global_text_token=num_global_text_token
            )
            FluxNewAttnProcessor.text_valid_masks = attn_masks
        
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                if image_embeds is not None:
                    self._joint_attention_kwargs["ip_adapter_image_embeds"] = image_embeds
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                now_steps = i
                do_branch = now_steps < blend_step
                # latents = latents[:, :ori_latents.shape[1], :]
                # latent_image_ids = latent_image_ids[:ori_latents.shape[1], :]
                instance_latent_image_ids_list = []
                # instance_latents_list = []
                instance_idx_list = []
                instance_hw_list = []
                extra_latent_image_ids_list = []
                instance_num = len(instance_box_list)
                image_token_H_list = [height]
                image_token_W_list = [width]

                for j in range(instance_num):
                    instance_box = instance_box_list[j]

                    def box_to_grid_region(box, H, W):
                        import math
                        c1, r1, c2, r2 = box
                        c1 = max(0.0, min(1.0, c1))
                        r1 = max(0.0, min(1.0, r1))
                        c2 = max(0.0, min(1.0, c2))
                        r2 = max(0.0, min(1.0, r2))
                        if c2 < c1:
                            c1, c2 = c2, c1
                        if r2 < r1:
                            r1, r2 = r2, r1
                        c1 = int(math.floor(W * c1))
                        c2 = int(math.ceil(W * c2))
                        r1 = int(math.floor(H * r1))
                        r2 = int(math.ceil(H * r2))
                        c1 = max(0, min(W, c1))
                        c2 = max(0, min(W, c2))
                        r1 = max(0, min(H, r1))
                        r2 = max(0, min(H, r2))
                        if c2 <= c1 or r2 <= r1:
                            return None, 0, 0
                        rows = torch.arange(r1, r2, device=latents.device)
                        cols = torch.arange(c1, c2, device=latents.device)
                        grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
                        instance_idx = (grid_r * W + grid_c).reshape(-1)
                        return instance_idx, r2 - r1, c2 - c1

                    instance_idx, instance_h, instance_w = box_to_grid_region(
                        instance_box, height // 16, width // 16
                    )
                    if instance_idx is None:
                        continue
                    assert instance_idx.numel() == instance_h * instance_w
                    if do_branch and now_steps == blend_step - 1:
                        extra_latent_image_ids_list.append(self._prepare_latent_image_ids(batch_size, instance_h, instance_w, device, latents.dtype))
                    else:
                        instance_latent_image_ids_list.append(latent_image_ids[instance_idx])
                    #instance_latents_list.append(latents[:, instance_idx, :].clone())
                    instance_idx_list.append(instance_idx)
                    instance_hw_list.append((instance_h, instance_w))
                    image_token_H_list.append(instance_h * 16)
                    image_token_W_list.append(instance_w * 16)
                if do_branch and now_steps == 0 and len(instance_idx_list) > 0:
                    instance_latents_list = [latents[:, idx, :].clone() for idx in instance_idx_list]
                    instance_latent_image_ids = torch.cat(instance_latent_image_ids_list, dim=0)
                    instance_latents = torch.cat(instance_latents_list, dim=1)

                    latent_image_ids = torch.cat([latent_image_ids, instance_latent_image_ids], dim=0)
                    latents = torch.cat([latents, instance_latents], dim=1)

                # after concat, calculate the index for each original instance token in new latents
                image_token_index_list = [list(range(ori_latents.shape[1]))]
                begin_index = ori_latents.shape[1]
                for (h_, w_) in instance_hw_list:
                    instance_latents_len = h_ * w_
                    image_token_index_list.append(list(range(begin_index, begin_index + instance_latents_len)))
                    begin_index += instance_latents_len


                
                self._joint_attention_kwargs['instance_text_index_lst'] = instance_text_index_lst
                self._joint_attention_kwargs['position_mask_list'] = position_mask_list
                self._joint_attention_kwargs['seq_len'] = seq_len
                self._joint_attention_kwargs['instance_box_list'] = instance_box_list
                self._joint_attention_kwargs['hard_text_blocks_list'] = hard_text_blocks_list
                self._joint_attention_kwargs['bridge_image_token_index_list'] = image_token_index_list
                self._joint_attention_kwargs['image_token_H_list'] = image_token_H_list
                self._joint_attention_kwargs['image_token_W_list'] = image_token_W_list
                self._joint_attention_kwargs['now_steps'] = now_steps
                self._joint_attention_kwargs['num_inference_steps'] = num_inference_steps
                self._joint_attention_kwargs['vital_blocks_list'] = vital_blocks_list
                self._joint_attention_kwargs['blend_step'] = blend_step
                #self._joint_attention_kwargs['indices_list'] = indices_list
                if do_branch:
                    self._joint_attention_kwargs['blend_done'] = False
                else:
                    self._joint_attention_kwargs['blend_done'] = True




                #with self.transformer.cache_context("cond"):
                noise_pred = self.transformer(
                    hidden_states=latents,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    joint_attention_kwargs=self.joint_attention_kwargs,
                    return_dict=False,
                )[0]

                # if do_true_cfg:
                #     if negative_image_embeds is not None:
                #         self._joint_attention_kwargs["ip_adapter_image_embeds"] = negative_image_embeds

                #     with self.transformer.cache_context("uncond"):
                #         neg_noise_pred = self.transformer(
                #             hidden_states=latents,
                #             timestep=timestep / 1000,
                #             guidance=guidance,
                #             pooled_projections=negative_pooled_prompt_embeds,
                #             encoder_hidden_states=negative_prompt_embeds,
                #             txt_ids=negative_text_ids,
                #             img_ids=latent_image_ids,
                #             joint_attention_kwargs=self.joint_attention_kwargs,
                #             return_dict=False,
                #         )[0]
                #     noise_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)

                # compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                # blend step (t1): fuse instance branches back into the global placeholder
                # tokens by occlusion order, then discard the branch tokens.
                if do_branch and now_steps == blend_step - 1 and len(instance_idx_list) > 0:
                    attn_norm_list = []
                    attention_storage = FluxNewAttnProcessor.attention_storage
                    layer_counts = FluxNewAttnProcessor.layer_counts
                    step_key = f"last_{blend_step - 1}"
                    step_data = attention_storage[step_key]
                    step_counts = layer_counts.get(step_key, {})
                    for k in range(len(instance_idx_list)):
                        branch_key = f"branch_{k+1}"  # branch_1, branch_2, ..., branch_11
                        attn_data = step_data[branch_key]
                        index = indices_list[k]
                        count = step_counts.get(branch_key, 1)
                        attn_mean = (attn_data / max(count, 1)).float()

                        
                        if isinstance(index, str):
                            # 比如 "3:5"
                            if ":" in index:
                                start, end = map(int, index.split(":"))
                                indices = list(range(start, end))
                            else:
                                indices = [int(index)]
                        else:
                            indices = [index]
                        
                        attn_valid = attn_mean[:, indices].max(dim=1, keepdim=True)[0]
                        attn_min = attn_valid.min()  
                        attn_max = attn_valid.max()  
                        attn_norm = (attn_valid - attn_min) / (attn_max - attn_min + 1e-8)
                        attn_norm = attn_norm.view(1, -1)
                        attn_norm_list.append(attn_norm)
                         

                    for k in range(len(instance_idx_list)):
                        eps=1e-6
                        gamma=0.9
                        idx = instance_idx_list[k]
                        branch_index = image_token_index_list[k + 1]
                        h_k, w_k = instance_hw_list[k]
                        B = latents[:, branch_index, :]          # branch latent (denoised)
                        I = latents[:, idx, :]                   # global placeholder region
                        attn_norm = attn_norm_list[k]
                        attn_np = attn_norm.view(h_k, w_k).cpu().detach().numpy()
                        plt.imsave(f"attn_norm_{k}.png", attn_np, cmap='gray')
                        assert attn_norm.shape[1] == h_k * w_k, "尺寸不匹配！"
                        batch, _, C = B.shape
                        diff = (B - I).float()                                   # [batch, h*w, C]
                        med = diff.median(dim=1, keepdim=True).values            # per-channel median
                        mad = (diff - med).abs().median(dim=1, keepdim=True).values
                        sigma_bg = mad * 1.4826 + eps                            # robust scale
                        z1 = (diff / sigma_bg).pow(2).sum(dim=-1).sqrt()          # channel L2 -> [batch, h*w]
                        z1 = z1.pow(gamma)
                        # spatial smoothing on the h x w grid (3x3 average pooling)
                        z_grid = z1.view(batch, 1, h_k, w_k)
                        z_grid = F.avg_pool2d(z_grid, kernel_size=3, stride=1, padding=1)
                        z1 = z_grid.view(batch, h_k * w_k)
                        z1_min = z1.min(dim=1, keepdim=True).values
                        z1_max = z1.max(dim=1, keepdim=True).values
                        z1_norm = (z1 - z1_min) / (z1_max - z1_min + 1e-8)
                        Z = 0.8 * z1_norm + 1.0 * attn_norm
                        # soft threshold via 10th/90th percentiles
                        Z_grid = Z.view(batch, 1, h_k, w_k)
                        alpha_grid = Z_grid.clone()
                        # 定义图二中的超参数
                        lambda_val = 2.0   # lambda 值：越大越信任初始引导 Z，越小越平滑过渡
                        num_iters = 10     # 迭代步数：一般 5-15 步即可使边缘完美收敛过渡
                        kernel = torch.tensor([[0., 1., 0.],
                                               [1., 0., 1.],
                                               [0., 1., 0.]], dtype=torch.float32, device=B.device).view(1, 1, 3, 3)
                        for _ in range(num_iters):
                            # 使用 replicate 填充边界，防止图像边缘出现黑边或信息丢失
                            alpha_padded = F.pad(alpha_grid, (1, 1, 1, 1), mode='replicate')
                            # 卷积高效计算当前像素周围 4 个邻域的 alpha 之和：sum(alpha_p)
                            neighbor_sum = F.conv2d(alpha_padded, kernel, padding=0)
                            # alpha_{k+1} = (1 / (4 + lambda)) * (sum(alpha_p) + lambda * Z)
                            alpha_grid = (neighbor_sum + lambda_val * Z_grid) / (4.0 + lambda_val)
                        # 将最终计算完成的 alpha 展平，并转换为与 B 相同的 Tensor 格式
                        alpha = alpha_grid.view(batch, h_k * w_k, 1).to(B.dtype)

                        #alpha = self._estimate_alpha(B, I, h_k, w_k)  # [batch, h*w, 1]
                        print(f"attn_norm mean: {attn_norm.mean()}, z1 mean: {z1_norm.mean()}")
                        print(f'blend k={k}  ||B-I||={(B - I).norm().item():.4f}  '
                              f'|I|={I.norm().item():.2f}  alpha_mean={alpha.mean().item():.3f}')
                        latents[:, idx, :] = alpha * B + (1.0 - alpha) * I
                        # DEBUG: decode the global box region right after blend
                        #self._debug_decode_save(latents[:, idx, :].clone(), h_k * 16, w_k * 16, f'debug_globalbox_{k}_after.png')
                    # discard branch tokens, return to global-only sequence
                    #latents = latents[:, :ori_latents.shape[1], :] 
                    if len(extra_latent_image_ids_list) > 0:
                        latent_image_ids = latent_image_ids[:ori_latents.shape[1], :]
                        extra_latent_image_ids = torch.cat(extra_latent_image_ids_list, dim=0) 
                        latent_image_ids = torch.cat([latent_image_ids, extra_latent_image_ids], dim=0)
                    # DEBUG: decode the whole global latent right after the blend step
                    #self._debug_decode_save(latents[:, :ori_latents.shape[1], :].clone(), height, width, 'debug_after_blend_full.png')
                    # reset cached attention masks so phase B uses fresh full attention
                    prompt_embeds = None
                    pooled_prompt_embeds = None
                    # prompt_inter = prompt_2
                    # prompt_inter = prompt_inter.replace("$BREAKFLAG$", " ")
                    prompt_2 = prompt_2.split("$BREAKFLAG$", 1)
                    prompt_2 = "$BREAKFLAG$".join([prompt, prompt_2[1]])
                    print(prompt_2)
                    (
                        prompt_embeds,
                        pooled_prompt_embeds,
                        text_ids,
                        instance_text_index_lst,
                        seq_len,
                        _attention_masks_dict
                    ) = self.encode_prompt(
                        prompt=prompt,
                        prompt_2=prompt_2,
                        prompt_embeds=None,
                        pooled_prompt_embeds=None,
                        device=device,
                        num_images_per_prompt=num_images_per_prompt,
                        max_sequence_length=max_sequence_length,
                        lora_scale=lora_scale,
                        num_instance_text_token=num_instance_text_token,
                        num_global_text_token=num_global_text_token,
                    )
                FluxNewAttnProcessor.soft_mask = None
                FluxNewAttnProcessor.hard_mask = None
                FluxNewAttnProcessor.guidance_mask = None
                FluxNewAttnProcessor.guidance_mask2 = None
                FluxNewAttnProcessor.counter = 0


                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        image_list = []
        # after the blend step the branch tokens are discarded, so only the global
        # latent remains; decode it as the single composited image.
        now_latents = latents[:, :ori_latents.shape[1], :]

        # DEBUG: decode the final (fully-denoised) branch image tokens
        for k in range(len(instance_hw_list)):
            branch_index = image_token_index_list[k + 1]
            h_k, w_k = instance_hw_list[k]
            self._debug_decode_save(
                latents[:, branch_index, :].clone(), h_k * 16, w_k * 16,
                f'debug_final_branch_{k}.png'
            )

        now_latents = self._unpack_latents(now_latents, height, width, self.vae_scale_factor)
        now_latents = (now_latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        image = self.vae.decode(now_latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)
        image_list.append(image)

        # Offload all models
        self.maybe_free_model_hooks()
        
        # 可视化注意力图
        if visualize_attn and FluxNewAttnProcessor.attention_storage:
            from visualize_attention import visualize_and_save_attention
            # 将 branch_hw 字典转为按分支顺序排列的列表
            branch_hw = FluxNewAttnProcessor.branch_hw
            hw_list = [branch_hw[k] for k in sorted(branch_hw.keys())]
            visualize_and_save_attention(
                FluxNewAttnProcessor.attention_storage,
                FluxNewAttnProcessor.layer_counts,
                FluxNewAttnProcessor.text_valid_masks,
                instance_hw_list=hw_list,
                output_dir="attention_vis",
                target_steps=FluxNewAttnProcessor.capture_steps,
                tokenizer=self.tokenizer_2,
                text_input_ids=self._last_text_input_ids,
            )
            print(f"[注意力可视化] 已保存到 attention_vis/ 目录")

        if not return_dict:
            return (image,)

        return FluxPipelineOutput(images=image_list)

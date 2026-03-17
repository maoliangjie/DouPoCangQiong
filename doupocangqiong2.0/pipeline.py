import os
import numpy as np
import cv2
from PIL import Image

import torch
from diffusers import StableDiffusionImg2ImgPipeline

from stage2 import map_to_mard_palette_with_indices
from mard_221_palette import MARD_221


def generate_pixel_image_img2img(
    input_image_path,
    prompt,
    lora_path,
    out_dir,
    base_model_id="runwayml/stable-diffusion-v1-5",
    gen_size=(128, 128),
    pixel_size=(48, 48),
    strength=0.2,
    num_inference_steps=25,
    guidance_scale=3.5,
    negative_prompt="",
    pixelate_init=True,
    save_intermediate=True,
    use_lora=True,
    lora_scale=0.6,
    seed=42,
):
    """
    CPU 环境 Demo：图生图 + Pixel LoRA → 中分辨率图 → 下采样像素风 → 调色板映射。

    参数:
        input_image_path: 输入图像路径（用作图生图参考图）。
        prompt: 文本提示词（控制风格/细节）。
        lora_path: Pixel LoRA 权重路径（.safetensors 或 .bin）。
        out_dir: 输出目录。
        base_model_id: Stable Diffusion 基础模型 ID 或本地路径。
        gen_size: 生成分辨率 (w, h)，建议 128×128 左右。
        pixel_size: 目标像素尺寸 (w, h)，如 32×32 / 48×48。
        strength: 图生图强度（0~1），越大越偏离原图。
        num_inference_steps: 推理步数。
        guidance_scale: CFG 强度。
        negative_prompt: 负面提示词（抑制噪点/杂色/纹理）。
        pixelate_init: 是否先把参考图像素化再放大作为 init 图。
        save_intermediate: 是否保存中间图（未调色板映射）。
        use_lora: 是否启用 LoRA。
        lora_scale: LoRA 强度（越大越偏向像素风）。
        seed: 随机种子。



    返回:
        保存的像素化图像路径。
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) 加载 SD Img2Img + LoRA（CPU）
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        base_model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to("cpu")

    if use_lora:
        lora_path = lora_path.strip()
        if os.path.exists(lora_path):
            lora_path = os.path.abspath(lora_path)
            if os.path.isfile(lora_path):
                pipe.load_lora_weights(os.path.dirname(lora_path), weight_name=os.path.basename(lora_path))
            else:
                pipe.load_lora_weights(lora_path)
        else:
            # 视为 HuggingFace repo id
            pipe.load_lora_weights(lora_path)
        if hasattr(pipe, "set_lora_scale"):
            pipe.set_lora_scale(float(lora_scale))




    # 2) 读取输入图并缩放到生成尺寸
    init_image = Image.open(input_image_path).convert("RGB")
    init_image = init_image.resize((int(gen_size[0]), int(gen_size[1])), resample=Image.LANCZOS)

    if pixelate_init:
        init_small = init_image.resize((int(pixel_size[0]), int(pixel_size[1])), resample=Image.NEAREST)
        init_image = init_small.resize((int(gen_size[0]), int(gen_size[1])), resample=Image.NEAREST)

    # 3) 图生图生成中分辨率图像（RGB）
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=init_image,
        strength=float(strength),
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
    ).images[0]


    # 4) 下采样为像素风（NEAREST 保留像素块）
    image_small = image.resize((int(pixel_size[0]), int(pixel_size[1])), resample=Image.NEAREST)

    base = os.path.splitext(os.path.basename(input_image_path))[0]
    if save_intermediate:
        inter_path = os.path.join(out_dir, f"{base}_pixel_sd_img2img_raw.png")
        image_small.save(inter_path)

    # 5) 调色板映射（RGB → BGR → 映射 → 保存）
    rgb = np.array(image_small, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    palette_rgb = np.array(list(MARD_221.values()), dtype=np.uint8)
    mapped_bgr, _ = map_to_mard_palette_with_indices(bgr, palette_rgb)

    out_path = os.path.join(out_dir, f"{base}_pixel_sd_img2img.png")
    cv2.imwrite(out_path, mapped_bgr)
    return out_path



if __name__ == "__main__":
    # Demo 参数：修改输入图、prompt 和 LoRA 路径
    INPUT_IMAGE = "./src/2_2.jpg"
    PROMPT = "pixel art style, clean edges, simple shading"
    NEGATIVE_PROMPT = "blurry, noisy, messy, watercolor, detailed texture"
    LORA_PATH = "artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5"
    OUT_DIR = "./target"

    out = generate_pixel_image_img2img(
        input_image_path=INPUT_IMAGE,
        prompt=PROMPT,
        lora_path=LORA_PATH,
        out_dir=OUT_DIR,
        gen_size=(128, 128),
        pixel_size=(48, 48),
        strength=0.10,
        guidance_scale=2.5,
        negative_prompt=NEGATIVE_PROMPT,
        pixelate_init=True,
        save_intermediate=True,
        use_lora=True,
        lora_scale=0.3,
    )
    print("✅ 保存像素图:", out)




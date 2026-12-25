# BHS Gifts - gizli yuzlu cicek tablosu (Realistic Vision 5.1 + QR Code Monster)
import os, re
from typing import List
import torch
from PIL import Image
from cog import BasePredictor, Input, Path

def a1(s):  # (kelime:1.3) -> compel bicimi (kelime)1.3
    return re.sub(r"\(([^()]+):([\d.]+)\)", r"(\1)\2", s)

class Predictor(BasePredictor):
    def setup(self):
        from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, AutoencoderKL, EulerDiscreteScheduler
        from compel import Compel
        cn = ControlNetModel.from_pretrained("/m/qrm", torch_dtype=torch.float16)
        vae = AutoencoderKL.from_pretrained("/m/vae", torch_dtype=torch.float16)
        p = StableDiffusionControlNetPipeline.from_pretrained("/m/rv51", controlnet=cn, vae=vae, safety_checker=None,
                                                              requires_safety_checker=False, torch_dtype=torch.float16).to("cuda")
        p.scheduler = EulerDiscreteScheduler.from_config(p.scheduler.config)
        p.set_progress_bar_config(disable=True)
        self.pipe = p
        self.compel = Compel(tokenizer=p.tokenizer, text_encoder=p.text_encoder, truncate_long_prompts=False)

    def predict(
        self,
        control: Path = Input(description="Gri kontrol gorseli (yuzler)"),
        prompts: str = Input(description="Promptlar, '|||' ile ayrilmis; her biri bir gorsel", default="flowers"),
        negative: str = Input(default="lowres, worst quality, blurry"),
        width: int = Input(default=576),
        height: int = Input(default=816),
        steps: int = Input(default=30, ge=10, le=60),
        guidance: float = Input(default=7.5),
        strength: float = Input(default=1.6, ge=0, le=4),
        cstart: float = Input(default=0.0),
        cend: float = Input(default=1.0),
        seed: int = Input(default=-1),
        warmup: bool = Input(default=False, description="Sadece modeli isit"),
    ) -> List[Path]:
        if warmup:
            return []
        W, H = width - width % 8, height - height % 8
        ctrl = Image.open(str(control)).convert("RGB").resize((W, H), Image.LANCZOS)
        neg = self.compel(a1(negative))
        outs = []
        for i, pr in enumerate([x.strip() for x in prompts.split("|||") if x.strip()][:4]):
            pe = self.compel(a1(pr))
            pe2, ne2 = self.compel.pad_conditioning_tensors_to_same_length([pe, neg])
            s = seed + i if seed >= 0 else int.from_bytes(os.urandom(4), "little")
            img = self.pipe(prompt_embeds=pe2, negative_prompt_embeds=ne2, image=ctrl, width=W, height=H,
                            num_inference_steps=steps, guidance_scale=guidance,
                            controlnet_conditioning_scale=strength,
                            control_guidance_start=cstart, control_guidance_end=cend,
                            generator=torch.Generator("cuda").manual_seed(s)).images[0]
            out = f"/tmp/out{i}.jpg"
            img.save(out, "JPEG", quality=95)
            outs.append(Path(out))
        return outs

"""Qwen inference adapter for the verified Kaggle GPU environment."""

from time import perf_counter


class QwenGenerator:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

    @classmethod
    def load(cls, config):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        if torch.cuda.device_count() != 2:
            raise RuntimeError("Expected two GPUs for the tested loading configuration")
        tokenizer = AutoTokenizer.from_pretrained(
            config["model_id"], revision=config["revision"]
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            config["model_id"],
            revision=config["revision"],
            dtype=getattr(torch, config["dtype"]),
            device_map="balanced",
            max_memory={0: "13GiB", 1: "13GiB"},
        )
        if any(d in ("cpu", "disk") for d in model.hf_device_map.values()):
            raise RuntimeError("Unexpected CPU or disk offloading")
        model.eval()
        return cls(model, tokenizer, config)

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate(self, question, evidence):
        import torch

        messages = [
            {"role": "system", "content": self.config["system_prompt"]},
            {
                "role": "user",
                "content": f"Evidence:\n{evidence}\n\nQuestion: {question}",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config["enable_thinking"],
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(self.model.get_input_embeddings().weight.device)
        devices = range(torch.cuda.device_count())
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config["max_new_tokens"],
                do_sample=self.config["do_sample"],
                use_cache=True,
            )
        for device in devices:
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        generated = outputs[0, inputs.input_ids.shape[1] :]
        return {
            "raw_output": self.tokenizer.decode(
                generated, skip_special_tokens=True
            ).strip(),
            "input_tokens": inputs.input_ids.shape[1],
            "output_tokens": generated.numel(),
            "seconds": round(elapsed, 3),
            "peak_gpu_gib": [
                round(torch.cuda.max_memory_allocated(d) / 2**30, 3) for d in devices
            ],
        }

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def load_model_vllm(model_name_or_path: str):
    """Load a local path or Hugging Face model identifier with vLLM."""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    llm = LLM(
        model=model_name_or_path,
        tensor_parallel_size=torch.cuda.device_count(),
        max_model_len=2048,
        gpu_memory_utilization=0.85,
        max_logprobs=1,
        dtype="bfloat16",
    )
    return llm, tokenizer


def llm_response_vllm(llm, prompts, max_tokens=2048):
    sampling_params = SamplingParams(
        temperature=0.0, top_p=1.0, max_tokens=max_tokens, logprobs=1
    )
    outputs = llm.generate(prompts, sampling_params)

    res = []
    for output in outputs:
        generated_text = output.outputs[0].text
        res.append(generated_text)
    return res

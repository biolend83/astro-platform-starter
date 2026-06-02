#!/usr/bin/env python3
"""
Unified runner for DeepSeek and Qwen workflows.

Usage:
  python run_infer.py deepseek-cast --fp8-path ... --bf16-out ...
  python run_infer.py deepseek-convert --hf-ckpt ... --save ... --n-experts 256 --mp 16
  python run_infer.py qwen-gptq --model-dir ... --calib-data ... --out ... --bits 4
  python run_infer.py serve --backend transformers --model-path ... --port 8000
"""
import argparse
import subprocess
import sys
import os


def run_subprocess(cmd, cwd=None, env=None):
    print("RUN:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=cwd, env=env)
    if res.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(cmd)} (code {res.returncode})")


def deepseek_cast(fp8_path, bf16_out):
    script = os.path.join("DeepSeek-V3", "inference", "fp8_cast_bf16.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"DeepSeek fp8_cast_bf16.py not found at {script}. Clone DeepSeek-V3 into ./DeepSeek-V3 or provide script.")
    cmd = [sys.executable, script, "--input-fp8-hf-path", fp8_path, "--output-bf16-hf-path", bf16_out]
    run_subprocess(cmd)


def deepseek_convert(hf_ckpt, save_path, n_experts, mp):
    script = os.path.join("DeepSeek-V3", "inference", "convert.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"DeepSeek convert.py not found at {script}. Clone DeepSeek-V3 into ./DeepSeek-V3 or provide script.")
    cmd = [sys.executable, script, "--hf-ckpt-path", hf_ckpt, "--save-path", save_path, "--n-experts", str(n_experts), "--model-parallel", str(mp)]
    run_subprocess(cmd)


def qwen_gptq(model_dir, calib_data, out_dir, bits):
    script = os.path.join("Qwen", "run_gptq.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"Qwen run_gptq.py not found at {script}. Clone Qwen into ./Qwen or provide script.")
    cmd = [sys.executable, script, "--model_name_or_path", model_dir, "--data_path", calib_data, "--out_path", out_dir, "--bits", str(bits)]
    run_subprocess(cmd)


def serve_transformers(model_path, port):
    from fastapi import FastAPI
    import uvicorn
    from transformers import AutoTokenizer, AutoModelForCausalLM

    app = FastAPI()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", trust_remote_code=True).eval()

    @app.post("/generate")
    async def gen(payload: dict):
        prompt = payload.get("prompt", "")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=payload.get("max_new_tokens", 64))
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        return {"text": text}

    print(f"Starting transformers server at http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)


def serve_vllm(model_path, port, tensor_parallel_size=1):
    cmd = [
        sys.executable, "-m", "fastchat.serve.vllm_worker",
        "--model-path", model_path,
        "--trust-remote-code",
        "--dtype", "bfloat16"
    ]
    if tensor_parallel_size and tensor_parallel_size > 1:
        cmd += ["--tensor-parallel-size", str(tensor_parallel_size)]
    run_subprocess(cmd)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("deepseek-cast")
    p.add_argument("--fp8-path", required=True)
    p.add_argument("--bf16-out", required=True)

    p = sub.add_parser("deepseek-convert")
    p.add_argument("--hf-ckpt", required=True)
    p.add_argument("--save", required=True)
    p.add_argument("--n-experts", type=int, required=True)
    p.add_argument("--mp", type=int, required=True)

    p = sub.add_parser("qwen-gptq")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--calib-data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bits", type=int, default=4)

    p = sub.add_parser("serve")
    p.add_argument("--backend", choices=["transformers","vllm"], default="transformers")
    p.add_argument("--model-path", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tp", type=int, default=1)

    args = parser.parse_args()
    if args.cmd == "deepseek-cast":
        deepseek_cast(args.fp8_path, args.bf16_out)
    elif args.cmd == "deepseek-convert":
        deepseek_convert(args.hf_ckpt, args.save, args.n_experts, args.mp)
    elif args.cmd == "qwen-gptq":
        qwen_gptq(args.model_dir, args.calib_data, args.out, args.bits)
    elif args.cmd == "serve":
        if args.backend == "transformers":
            serve_transformers(args.model_path, args.port)
        else:
            serve_vllm(args.model_path, args.port, tensor_parallel_size=args.tp)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
